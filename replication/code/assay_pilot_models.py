"""
assay_pilot_models.py -- measure candidate agent configurations on a small
sample of tasks BEFORE paying for the logging pass.

    python3 assay_pilot_models.py --config ../configs/default.yaml \
        --benchmark <benchmark_dir> --backend docker \
        --image assay-pilot:latest --tasks 20 --workers 4

What it answers, and what it cannot
  CAN: is a cell stuck near 0% or near 100%; do the programs run in this
       environment at all; what does one attempt cost and how long does it
       take; how many repair rounds a scaffold actually uses.
  CANNOT: separate two models whose success rates differ by a few points. On
       20 tasks one task is five points. The decision rule below therefore
       turns on the band and on cost, never on a small difference.

The task sample is stratified by discipline and drawn from a recorded seed, so
the same sample can be redrawn later. Every attempt's result, cost and failure
mode is written to the output file; the printed table is a summary of it.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assay_sab_adapter as A          # noqa: E402
import assay_verifiers as V            # noqa: E402
from assay_openrouter import OpenRouter  # noqa: E402
from assay_sandbox import Sandbox      # noqa: E402

LOCK = threading.Lock()


def sample_tasks(tasks, n, seed):
    by_domain = defaultdict(list)
    for t in tasks:
        by_domain[t["domain"]].append(t)
    rng = random.Random(seed)
    picked, domains = [], sorted(by_domain)
    per = max(1, n // len(domains))
    for d in domains:
        pool = sorted(by_domain[d], key=lambda t: int(t["task_id"]))
        picked += rng.sample(pool, min(per, len(pool)))
    rest = [t for t in tasks if t not in picked]
    rng.shuffle(rest)
    picked += rest[:max(0, n - len(picked))]
    return sorted(picked, key=lambda t: int(t["task_id"]))


def run_one(cell, task, client, sandbox, cfg, ws_root, grader, out_path, budget):
    name, agent_cfg = cell
    if client.spend() > budget:
        return {"cell": name, "task": task["task_id"], "skipped": "budget"}
    ws = os.path.join(ws_root, f"{name}_{task['task_id']}")
    t0 = time.time()
    try:
        agent = A.SABAgent(agent_cfg, client, sandbox, cfg)
        att = agent.attempt(task, seed=20260920 + int(task["task_id"]), index=1, ws_root=ws)
        ev = A.evaluate(task, att.run_meta["workspace"], sandbox,
                        grader_model=grader["model"], grader_provider=grader["provider"],
                        api_key=client.key, base_url=cfg["routing"]["base_url"],
                        run_meta=att.run_meta)
        rec = {"cell": name, "task": task["task_id"], "domain": task["domain"],
               "figure_task": A.is_figure_task(sandbox.benchmark_dir, task["eval_script_name"]),
               "correct": ev["correct"], "failure_mode": ev.get("failure_mode"),
               "eval_error": (ev.get("error") or "")[:300],
               "executed": att.executed, "v1": V.v1_executes(att), "v2": V.v2_schema(att),
               "wrote_output": att.run_meta["wrote_declared_output"],
               "repair_rounds": att.run_meta["repair_rounds"],
               "empty_generation": att.run_meta["empty_generation"],
               "exit_code": att.run_meta["exit_code"], "timed_out": att.run_meta["timed_out"],
               "oom_killed": att.run_meta["exit_code"] == 137,
               "tokens": att.cost_tokens, "usd": att.run_meta["usd"],
               "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        rec = {"cell": name, "task": task["task_id"], "error": f"{type(e).__name__}: {e}"[:300],
               "seconds": round(time.time() - t0, 1)}
    with LOCK:
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done = sum(1 for _ in open(out_path))
        print(f"  [{done:3d}] {name:22} task {task['task_id']:>3} "
              f"correct={str(rec.get('correct')):5} ran={str(rec.get('executed')):5} "
              f"{rec.get('seconds')}s ${rec.get('usd', 0)}", flush=True)
    return rec


def summarise(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cells = defaultdict(list)
    for r in rows:
        cells[r["cell"]].append(r)
    print(f"\n{'cell':24}{'n':>4}{'correct':>9}{'ran':>7}{'wrote':>7}{'repairs':>9}"
          f"{'$/attempt':>11}{'sec':>7}{'install_fail':>13}{'empty':>7}")
    for name in sorted(cells):
        rs = [r for r in cells[name] if "error" not in r and "skipped" not in r]
        if not rs:
            print(f"{name:24}{'-':>4} (hepsi hata)")
            continue
        ok = [r for r in rs if r["correct"] is not None]
        sr = 100 * sum(bool(r["correct"]) for r in ok) / max(len(ok), 1)
        print(f"{name:24}{len(rs):>4}{sr:>8.0f}%"
              f"{100*sum(r['executed'] for r in rs)/len(rs):>6.0f}%"
              f"{100*sum(r['wrote_output'] for r in rs)/len(rs):>6.0f}%"
              f"{sum(r['repair_rounds'] for r in rs)/len(rs):>9.1f}"
              f"{sum(r['usd'] for r in rs)/len(rs):>11.4f}"
              f"{sum(r['seconds'] for r in rs)/len(rs):>7.0f}"
              f"{sum(r['exit_code'] in (90, 91) for r in rs):>13}"
              f"{sum(r['empty_generation'] for r in rs):>7}")
    print("\nPRE-REGISTERED RULE: every cell must sit inside 5%-80%. If both candidates "
          "clear it, take the cheaper one; a few points of difference on 20 tasks is noise.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--backend", default="docker")
    ap.add_argument("--image", required=True)
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("--out", default="../results/pilot_models.jsonl")
    ap.add_argument("--ws-root", default="/tmp/assay_pilot_ws")
    # Per-container caps. Three workers at 8g each oversubscribe a 12 GB Docker VM,
    # and a task killed for host memory pressure looks exactly like a task the model
    # failed -- which would bias the very numbers this pilot exists to measure.
    ap.add_argument("--memory", default="3g")
    ap.add_argument("--cpus", default="2")
    ap.add_argument("--site-dir", default=None,
                    help="directory of pip --target packages to bind read-only (cluster)")
    ap.add_argument("--candidates", nargs="+", required=True,
                    help="name=model, e.g. deepseek=deepseek/deepseek-v4-pro-0813")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    client = OpenRouter(cfg["routing"])
    sandbox = Sandbox(args.backend, args.image, os.path.expanduser(args.benchmark),
                      pip_cache=os.path.join(args.ws_root, "pipcache"), timeout=900,
                      memory=args.memory, cpus=args.cpus, site_dir=args.site_dir)
    client.verify_pins()      # a wrong provider tag 404s every call
    print("sandbox python:", sandbox.selftest())

    tasks = sample_tasks(A.load_tasks(), args.tasks, args.seed)
    print(f"{len(tasks)} task sampled (seed {args.seed}): "
          f"{', '.join(t['task_id'] for t in tasks)}")

    cells = []
    for spec in args.candidates:
        nick, model = spec.split("=", 1)
        family = "open_weight" if "deepseek" in model or "qwen" in model else "proprietary"
        for scaffold in ("direct", "self_debug"):
            cells.append((f"{nick}-{scaffold}",
                          {"id": f"{nick}_{scaffold}", "model_family": family,
                           "scaffold": scaffold, "temperature": cfg["agents"][0]["temperature"],
                           "backbone": model}))

    grader = {"model": cfg["evaluator"]["figure_grader"],
              "provider": (cfg["routing"]["pin"][cfg["evaluator"]["figure_grader"]]["order"][0])}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").close()

    jobs = [(c, t) for c in cells for t in tasks]
    print(f"{len(jobs)} attempts over {len(cells)} cells, {args.workers} workers, "
          f"budget ${args.budget}\n")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, c, t, client, sandbox, cfg, args.ws_root, grader,
                          args.out, args.budget) for c, t in jobs]
        for _ in as_completed(futs):
            pass
    print(f"\nfinished in {(time.time()-t0)/60:.0f} min, spent ${client.spend()}")
    summarise(args.out)
    with open(os.path.splitext(args.out)[0] + "_calls.json", "w") as fh:
        json.dump({"pins": client.pin_manifest(), "calls": client.calls}, fh, indent=1)


if __name__ == "__main__":
    main()
