"""
assay_e1_run.py -- E1, the logging pass. The only step that costs money.

    python3 assay_e1_run.py --config ../configs/default.yaml \
        --benchmark /path/to/benchmark --backend apptainer \
        --image images/py310full.sif --shard 0 --shards 8

THE RULES THE RUNBOOK PUTS ABOVE EVERYTHING
  1. All N attempts run UNCONDITIONALLY. Nothing stops a pair early when a
     verifier accepts; that would freeze one stopping rule into the data.
  2. Gold labels never touch a verifier. Correctness is produced in a separate
     container invocation which is the ONLY one that can see the reference
     material; the solver's container is mounted datasets-only.
  3. An infrastructure failure is never written as a scientific label. If the
     evaluator or the grader cannot be reached, the pair is retried and then
     abandoned -- never recorded as "the answer was wrong".

WHAT CHANGED AFTER THE PRE-LAUNCH REVIEW (21 Sep 2026), and why
  * Shards are whole TASKS, all four agents together. Sharding by pair index put
    one agent in each shard, so a budget-limited run would have left some agents
    with no data at all instead of a smaller complete experiment.
  * The secondary grader now grades a fixed, seed-chosen sample of attempts,
    identical across shards, instead of every figure attempt.
  * Grader dollars are added to the run's spend. Those calls are made inside the
    evaluation container and were invisible to the budget guard -- about half the
    true cost of the run.
  * The agreement verifier is logged in two forms, one of which uses only earlier
    attempts. The form that compares against all ten cannot be replayed as a stop
    signal: attempt 1 would be accepted because attempt 10 matched it.
  * Rows carry per-component cost and tokens, the primary grader's scores, the
    reasons an attempt ended, and a pointer into a durable artifact bundle, so
    E2-E9 and the qualitative pass do not depend on scratch surviving.
  * Provenance is verified rather than copied: dataset revision, benchmark tree,
    E1 source, container and judge prompt are all hashed and checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assay_sab_adapter as A          # noqa: E402
import assay_verifiers as V            # noqa: E402
from assay_openrouter import OpenRouter  # noqa: E402
from assay_sandbox import Sandbox      # noqa: E402

LOCK = threading.Lock()
INFRA_FAILURES = ("grader_unavailable", "evaluator_did_not_run")
CODE_FILES = ("assay_e1_run.py", "assay_sab_adapter.py", "assay_sab_grader.py",
              "assay_sandbox.py", "assay_openrouter.py", "assay_verifiers.py",
              "assay_metrics.py")


# ---------------------------------------------------------------- provenance
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: str) -> str:
    """Hash of a directory's shape: every relative path and size, sorted. Cheap
    on a 4 GB tree and enough to catch a different or partial benchmark copy."""
    h = hashlib.sha256()
    for dirpath, dirnames, names in os.walk(root):
        dirnames.sort()
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            h.update(os.path.relpath(p, root).encode())
            h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()


def hash_code(code_dir: str) -> dict:
    return {f: sha256_file(os.path.join(code_dir, f))
            for f in CODE_FILES if os.path.exists(os.path.join(code_dir, f))}


def check_judge_prompt(cfg, config_dir: str) -> str:
    path = os.path.join(config_dir, os.path.basename(cfg["verifiers"]["judge_prompt_file"]))
    got = sha256_file(path)
    want = cfg["verifiers"].get("judge_prompt_sha256")
    if want and got != want:
        raise SystemExit(
            f"judge prompt hash mismatch.\n  config: {want}\n  file:   {got}\n"
            "v4 and v5 must be asked the identical question, and the manifest must "
            "record which question that was. Refusing to run.")
    return got


# -------------------------------------------------------------------- sampling
def secondary_sample(tasks, agents, n_attempts, sample_size, seed, benchmark_dir) -> set:
    """The fixed set of attempts the second grader will re-score.

    Chosen by hashing the key with the recorded seed and taking the lowest
    `sample_size`, so every shard computes the same set without coordinating,
    and the set is reproducible from the config alone.
    """
    if not sample_size:
        return set()
    eligible = [f"{a['id']}|{t['task_id']}|{j}"
                for t in tasks if A.is_figure_task(benchmark_dir, t["eval_script_name"])
                for a in agents for j in range(1, n_attempts + 1)]
    ranked = sorted(eligible, key=lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())
    return set(ranked[:int(sample_size)])


def attempt_seed(base: int, agent: str, task: str, j: int) -> int:
    h = hashlib.sha256(f"{agent}|{task}|{j}".encode()).hexdigest()
    return (base + int(h[:8], 16)) % (2 ** 31 - 1)


def completed_pairs(path: str, n_attempts: int) -> set:
    if not os.path.exists(path):
        return set()
    seen: dict = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                      # torn final line from a hard kill
            seen.setdefault((r["agent"], r["task"]), set()).add(r["attempt"])
    return {k for k, v in seen.items() if len(v) >= n_attempts}


# ------------------------------------------------------------------- one pair
def run_pair(agent_cfg, task, cfg, client, sandbox, args, judge_prompt, graders,
             secondary_keys):
    N = cfg["logging"]["attempts_per_pair"]
    thr = int(cfg["verifiers"].get("judge_accept_threshold", 50))
    jr = cfg["routing"].get("judge_reasoning")
    tol = float(cfg["verifiers"]["agreement_tolerance"])
    agent = A.SABAgent(agent_cfg, client, sandbox, cfg)
    is_fig = A.is_figure_task(sandbox.benchmark_dir, task["eval_script_name"])

    attempts, rows = [], []
    try:
        return _run_pair_body(agent, agent_cfg, task, cfg, client, sandbox, args,
                              judge_prompt, graders, secondary_keys, N, thr, jr,
                              tol, is_fig, attempts, rows)
    finally:
        # A pair can be abandoned mid-flight -- a judge reply we refuse to guess
        # at, a grader that never comes back. Its workspaces are ~13 000 files
        # each, and leaking them on every abandoned pair walks back into the
        # inode exhaustion this cleanup exists to prevent.
        if not args.keep_workspaces:
            _drop_workspaces(attempts, args)


def _drop_workspaces(attempts, args) -> None:
    for att in attempts:
        ws = (getattr(att, "run_meta", None) or {}).get("workspace", "")
        if ws and os.path.isdir(ws) and os.path.abspath(ws).startswith(
                os.path.abspath(args.ws_root) + os.sep):
            shutil.rmtree(ws, ignore_errors=True)


def _run_pair_body(agent, agent_cfg, task, cfg, client, sandbox, args, judge_prompt,
                   graders, secondary_keys, N, thr, jr, tol, is_fig, attempts, rows):
    for j in range(1, N + 1):                      # RULE 1: unconditional
        key = f"{agent_cfg['id']}|{task['task_id']}|{j}"
        seed = attempt_seed(cfg["logging"]["seed_base"], agent_cfg["id"], task["task_id"], j)
        ws_root = os.path.join(args.ws_root, f"{agent_cfg['id']}_{task['task_id']}_{j}")
        att = agent.attempt(task, seed=seed, index=j, ws_root=ws_root)

        ev = evaluate_with_retry(task, att, sandbox, cfg, client, graders["primary"],
                                 args, key, tries=args.grader_retries)
        second = {}
        if is_fig and key in secondary_keys:
            for gm in graders["secondary"]:
                ev2 = evaluate_with_retry(task, att, sandbox, cfg, client, gm, args, key,
                                          tries=args.grader_retries, soft=True)
                second[gm["model"]] = {"correct": ev2.get("correct"),
                                       "scores": ev2.get("grader_scores"),
                                       "failure_mode": ev2.get("failure_mode")}
        attempts.append(att)
        rows.append({"attempt": j, "seed": seed, "eval": ev, "secondary": second,
                     "meta": att.run_meta, "key": key})

    # verifier bits, once the whole pair exists (agreement is defined across it)
    fam = agent_cfg["model_family"]
    judges = cfg["verifiers"]["judge_models"]
    same_model = judges[fam]
    cross_model = next(v for k, v in judges.items() if k != fam)

    out = []
    for att, row in zip(attempts, rows):
        earlier = [p for p in attempts if p.index < att.index]
        v3_all = V.v3_agreement(att, attempts, tol)
        v3_causal = V.v3_agreement(att, earlier, tol) if earlier else None
        v4 = A.judge_attempt(client, same_model, judge_prompt, att, task, jr, thr,
                             f"v4:{agent_cfg['id']}:{task['task_id']}:{att.index}")
        v5 = A.judge_attempt(client, cross_model, judge_prompt, att, task, jr, thr,
                             f"v5:{agent_cfg['id']}:{task['task_id']}:{att.index}")
        v2 = V.v2_schema(att)
        m, ev = row["meta"], row["eval"]
        artifact = save_artifact(args, agent_cfg["id"], task["task_id"], att, m)
        out.append({
            "agent": agent_cfg["id"], "task": task["task_id"], "attempt": att.index,
            "correct": ev["correct"],
            "cost_tokens": att.cost_tokens + v4["tokens"] + v5["tokens"],
            "seed": row["seed"],
            "verifiers": {
                "v1_executes": V.v1_executes(att),
                "v2_schema": v2,
                # NOT a deployable stop signal: compares against attempts that do
                # not exist yet at this point in a stop-and-ship replay.
                "v3_agreement_allpeers": v3_all,
                # Causal version. Its acceptance rate rises with attempt index by
                # construction, which violates the stationary per-attempt model
                # E4 assumes, so it is excluded from the primary analysis too.
                "v3_agreement_causal": v3_causal,
                "v4_judge_same_family": v4["accept"],
                "v5_judge_cross_family": v5["accept"],
                # v2 OR v5, and a disjunction with an unknown side is only
                # decided when the known side is True. bool(False or None) is
                # False, which would quietly turn "we could not read the judge"
                # into "the judge rejected it" and bias alpha downward.
                "v6_schema_or_cross": (True if v2 else v5["accept"]),
            },
            "judge_scores": {"v4": v4["score"], "v5": v5["score"]},
            "judge_models": {"v4": same_model, "v5": cross_model},
            "primary_grader_scores": ev.get("grader_scores"),
            "secondary_graders": row["secondary"],
            "in_secondary_sample": row["key"] in secondary_keys,
            "figure_task": is_fig, "domain": task["domain"],
            "cost": {"solver_tokens": att.cost_tokens, "solver_usd": m["usd"],
                     "v4_tokens": v4["tokens"], "v4_usd": v4["usd"],
                     "v5_tokens": v5["tokens"], "v5_usd": v5["usd"],
                     "primary_grader_usd": ev.get("grader_usd", 0.0),
                     "secondary_grader_usd": round(sum(
                         (s or {}).get("usd", 0.0) for s in row["secondary"].values()), 6)},
            "usd": round(m["usd"] + v4["usd"] + v5["usd"] + ev.get("grader_usd", 0.0), 6),
            "repair_rounds": m["repair_rounds"], "hit_time_cap": m["hit_time_cap"],
            "prompt_truncated": m["prompt_truncated"], "finish_reason": m.get("finish_reason"),
            "wrote_declared_output": m["wrote_declared_output"],
            "exit_code": m["exit_code"], "timed_out": m["timed_out"],
            "empty_generation": m["empty_generation"],
            "failure_mode": ev.get("failure_mode"),
            "eval_error": (ev.get("error") or "")[:300],
            "run_seconds": m["run_seconds"],
            "program_sha256": hashlib.sha256(att.program.encode()).hexdigest(),
            "artifact_dir": artifact,
        })

    # Workspaces are dropped by run_pair's finally, which also covers a pair that
    # is abandoned part-way. They cannot go earlier than here: the judges render
    # the outputs and save_artifact copies them, both from the workspace.
    return out


def evaluate_with_retry(task, att, sandbox, cfg, client, grader, args, key,
                        tries: int = 3, soft: bool = False):
    """Gold label, retried on OUR failures only.

    A grader outage is not evidence that the answer was wrong. The benchmark
    scores a crashed program, a timeout and a missing output file as incorrect,
    and `evaluate` already does that; what must never happen is an unreachable
    grader being written as a label. After `tries` attempts this raises, the pair
    is abandoned, and the run picks it up again later.
    """
    last = None
    for k in range(tries):
        ev = A.evaluate(task, att.run_meta["workspace"], sandbox,
                        grader_model=grader["model"], grader_provider=grader["provider"],
                        api_key=client.key, base_url=cfg["routing"]["base_url"],
                        samples=int(cfg["evaluator"].get("figure_grader_samples", 3)),
                        run_meta=att.run_meta, grader_log=args.grader_log,
                        attempt_key=key)
        client.add_external_spend(ev.get("grader_usd", 0.0), f"grader:{grader['model']}")
        if ev.get("failure_mode") not in INFRA_FAILURES:
            return ev
        last = ev
        time.sleep(15 * (k + 1))
    if soft:
        return last
    raise RuntimeError(
        f"evaluator unreachable for {key} after {tries} tries: "
        f"{(last or {}).get('failure_mode')} {(last or {}).get('error', '')[:200]}")


def save_artifact(args, agent_id, task_id, att, meta) -> str:
    """A durable copy of what this attempt produced.

    The workspaces live on scratch, which is purged, and E9 needs the actual
    programs and figures months from now. Small and indexed by attempt key.
    """
    if not args.artifacts:
        return ""
    d = os.path.join(args.artifacts, f"{agent_id}__{task_id}__{att.index:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "program.py"), "w") as fh:
        fh.write(att.program)
    with open(os.path.join(d, "attempt.json"), "w") as fh:
        json.dump({"agent": agent_id, "task": task_id, "attempt": att.index,
                   "executed": att.executed, "stderr": att.stderr[:4000],
                   "outputs": att.outputs, "declared": att.declared_schema,
                   "meta": {k: v for k, v in meta.items() if k != "workspace"}},
                  fh, indent=1, default=str)
    ws = meta.get("workspace", "")
    src = os.path.join(ws, "pred_results")
    if os.path.isdir(src):
        import shutil
        for n in sorted(os.listdir(src))[:5]:
            p = os.path.join(src, n)
            if os.path.isfile(p) and os.path.getsize(p) < 4_000_000:
                shutil.copyfile(p, os.path.join(d, n))
    return d


# ----------------------------------------------------------------------- main
def _goldcheck_summary(args) -> dict:
    """Read the reference-solution check, if one has been run for this container."""
    path = getattr(args, "goldcheck", None) or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "goldcheck.jsonl")
    if not os.path.isfile(path):
        return {"status": "not run", "path": path}
    rows = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    ok = sorted((r["task"] for r in rows if r.get("wrote_output")), key=str)
    bad = sorted((r["task"] for r in rows if not r.get("wrote_output")), key=str)
    return {"status": "run", "path": path, "sha256": sha256_file(path),
            "n_checked": len(rows), "n_reference_runs": len(ok),
            "reference_fails": bad}


def manifest(cfg, client, args, tasks, code_dir, prompt_hash) -> dict:
    return {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(), "platform": platform.platform(),
        "python": sys.version.split()[0],
        "e1_code_sha256": hash_code(code_dir),
        "config_sha256": sha256_file(args.config),
        "judge_prompt_sha256": prompt_hash,
        "container_image": os.path.abspath(args.image),
        "container_sha256": sha256_file(args.image) if args.hash_image else "skipped",
        "benchmark_dir": os.path.abspath(args.benchmark),
        "benchmark_tree_sha256": hash_tree(args.benchmark),
        "benchmark_commit_config": cfg["portfolio"].get("repo_commit"),
        "dataset_revision": cfg["portfolio"].get("dataset_revision"),
        "split": cfg["portfolio"].get("split"),
        "n_tasks": len(tasks), "task_ids": [t["task_id"] for t in tasks],
        "attempts_per_pair": cfg["logging"]["attempts_per_pair"],
        "seed_base": cfg["logging"]["seed_base"],
        "agents": [{k: a.get(k) for k in ("id", "model_family", "backbone", "scaffold",
                                          "temperature")} for a in cfg["agents"]],
        "judge_models": cfg["verifiers"]["judge_models"],
        "judge_accept_threshold": cfg["verifiers"].get("judge_accept_threshold"),
        "figure_grader": cfg["evaluator"]["figure_grader"],
        "secondary_figure_graders": cfg["evaluator"].get("secondary_figure_graders"),
        "secondary_grader_sample": cfg["evaluator"].get("secondary_grader_sample"),
        "secondary_grader_seed": cfg["evaluator"].get("secondary_grader_seed"),
        "solver_reasoning": cfg["routing"].get("solver_reasoning"),
        "provider_pins": client.pin_manifest(),
        # Which tasks this container can run the benchmark's OWN reference
        # solution for. A task whose reference does not run here is one where a
        # zero for every agent may be the environment rather than the science,
        # and the difficulty strata E4b is built on would absorb it as genuine
        # difficulty. Recorded with the log rather than checked once and
        # forgotten, so the analysis can report the full portfolio and the
        # reference-runnable subset side by side.
        "goldcheck": _goldcheck_summary(args),
        "NOTE": ("Hosted endpoints change under a fixed name. The pins record the "
                 "provider and the precision it declared on this date."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--backend", default="apptainer")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="../results/attempts.jsonl")
    ap.add_argument("--grader-log", default="../results/grader_calls.jsonl")
    ap.add_argument("--artifacts", default="../results/artifacts")
    ap.add_argument("--ws-root", default="/tmp/assay_e1_ws")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=400.0)
    ap.add_argument("--goldcheck", default=None,
                    help="reference-solution check to record in the manifest; "
                         "defaults to goldcheck.jsonl beside the output")
    ap.add_argument("--keep-workspaces", action="store_true",
                    help="do not delete an attempt workspace once its pair is "
                         "logged. For debugging one pair; a full run needs "
                         "terabytes with this on.")
    ap.add_argument("--grader-retries", type=int, default=3)
    ap.add_argument("--memory", default="8g")
    ap.add_argument("--cpus", default="2")
    ap.add_argument("--site-dir", default=None)
    ap.add_argument("--limit-tasks", type=int, default=None)
    ap.add_argument("--task-ids", default=None,
                    help="comma-separated task ids to run instead of the whole "
                         "split. For gating one kind of task (a figure task "
                         "exercises the grader path that a CSV task does not) "
                         "and for re-running a single pair.")
    ap.add_argument("--attempts", type=int, default=None,
                    help="override attempts_per_pair; for the pre-launch gate test only")
    ap.add_argument("--hash-image", action="store_true",
                    help="sha256 the container (slow on a multi-GB SIF); do it once")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    code_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.dirname(os.path.abspath(args.config))
    for a in cfg["agents"]:
        if not a.get("backbone"):
            raise SystemExit(f"agents[{a['id']}].backbone is empty; fill the config first")
    if args.attempts:
        cfg["logging"]["attempts_per_pair"] = args.attempts
        print(f"!! attempts_per_pair overridden to {args.attempts}: gate test, not a run")
    prompt_hash = check_judge_prompt(cfg, config_dir)

    client = OpenRouter(cfg["routing"])
    client.require_pins_for(
        [a["backbone"] for a in cfg["agents"]]
        + list((cfg["verifiers"].get("judge_models") or {}).values())
        + [cfg["evaluator"]["figure_grader"]]
        + list(cfg["evaluator"].get("secondary_figure_graders") or []))
    client.verify_pins()                    # a wrong provider tag 404s every call
    remaining = client.key_limit_remaining()
    if remaining is not None:
        head_room = max(remaining - 3.0, 0.0) / max(args.shards, 1)
        if head_room < args.budget:
            print(f"key has ${remaining:.2f} left; this shard's share is ${head_room:.2f}. "
                  f"It stops cleanly there and resumes once the limit is raised.", flush=True)
            args.budget = head_room

    sandbox = Sandbox(args.backend, args.image, os.path.expanduser(args.benchmark),
                      pip_cache=os.path.join(args.ws_root, "pipcache"),
                      timeout=900, memory=args.memory, cpus=args.cpus,
                      site_dir=args.site_dir,
                      writable_datasets=cfg["portfolio"].get("writable_datasets"))
    judge_prompt = A.load_judge_prompt(
        os.path.join(config_dir, os.path.basename(cfg["verifiers"]["judge_prompt_file"])))

    tasks = A.load_tasks(cfg["portfolio"].get("split", "verified"),
                         limit=args.limit_tasks,
                         task_ids=(args.task_ids.split(",") if args.task_ids else None),
                         revision=cfg["portfolio"].get("dataset_revision"))
    if args.task_ids:
        want = [t.strip() for t in args.task_ids.split(",")]
        got = {t["task_id"] for t in tasks}
        missing = [t for t in want if t not in got]
        if missing:
            raise SystemExit(f"--task-ids asked for {missing}, which the split "
                             f"does not contain")

    # SHARD BY WHOLE TASK. Every shard runs all four agents on its own tasks, so a
    # run that stops early leaves complete tasks rather than complete agents, and
    # every shard carries the same mix of cheap and expensive cells, which makes an
    # equal split of the budget a fair one.
    my_tasks = [t for i, t in enumerate(tasks) if i % args.shards == args.shard]
    pairs = [(a, t) for t in my_tasks for a in cfg["agents"]]

    pins = cfg["routing"]["pin"]
    graders = {"primary": {"model": cfg["evaluator"]["figure_grader"],
                           "provider": pins[cfg["evaluator"]["figure_grader"]]["order"][0]},
               "secondary": [{"model": m, "provider": pins[m]["order"][0]}
                             for m in (cfg["evaluator"].get("secondary_figure_graders") or [])]}
    # The second-grader sample is drawn from the WHOLE split, never from whatever
    # subset this invocation happens to be running. Passing the filtered list
    # would make a re-run of one task re-derive the sample over that task alone,
    # so attempts that were never in the pre-registered 300 would be graded twice
    # and the agreement statistic would no longer be the one that was declared
    # before any label existed.
    sample_universe = tasks if not args.task_ids else A.load_tasks(
        cfg["portfolio"].get("split", "verified"),
        revision=cfg["portfolio"].get("dataset_revision"))
    secondary_keys = secondary_sample(
        sample_universe, cfg["agents"], cfg["logging"]["attempts_per_pair"],
        cfg["evaluator"].get("secondary_grader_sample"),
        cfg["evaluator"].get("secondary_grader_seed", 0), os.path.expanduser(args.benchmark))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.artifacts:
        os.makedirs(args.artifacts, exist_ok=True)
    if args.shards > 1:
        base, ext = os.path.splitext(args.out)
        args.out = f"{base}_shard{args.shard:02d}{ext}"
        gbase, gext = os.path.splitext(args.grader_log)
        args.grader_log = f"{gbase}_shard{args.shard:02d}{gext}"
    if args.shard == 0:
        # A subset re-run writes its own manifest. Overwriting the run's would
        # replace the provenance of 4 000 attempts with that of a handful.
        mname = "e1_manifest.json" if not args.task_ids else \
            f"e1_manifest_rerun_{args.task_ids.replace(',', '_')}.json"
        with open(os.path.join(os.path.dirname(os.path.abspath(args.out)),
                               mname), "w") as fh:
            json.dump(manifest(cfg, client, args, tasks, code_dir, prompt_hash),
                      fh, indent=2, default=str)

    # prove, from inside a solver container, that no reference material is reachable
    probe_ws = sandbox.make_workspace(os.path.join(args.ws_root, "_mountcheck"),
                                      "print('ok')\n", "probe")
    sandbox.assert_solver_cannot_see_gold(probe_ws)

    done = completed_pairs(args.out, cfg["logging"]["attempts_per_pair"])
    todo = [p for p in pairs if (p[0]["id"], p[1]["task_id"]) not in done]
    print(f"shard {args.shard}/{args.shards}: {len(my_tasks)} tasks x {len(cfg['agents'])} "
          f"agents = {len(pairs)} pairs, {len(pairs)-len(todo)} already complete, "
          f"{len(todo)} to run, {cfg['logging']['attempts_per_pair']} attempts each; "
          f"{len(secondary_keys)} attempts in the second-grader sample (all shards)",
          flush=True)

    t0 = time.time()

    def work(pair):
        if client.spend() > args.budget:
            return {"skipped": "budget"}
        try:
            rows = run_pair(pair[0], pair[1], cfg, client, sandbox, args, judge_prompt,
                            graders, secondary_keys)
        except Exception as e:
            print(f"  !! {pair[0]['id']} task {pair[1]['task_id']} abandoned: "
                  f"{type(e).__name__}: {e}"[:300], flush=True)
            return {"failed": str(e)[:200]}
        with LOCK:
            # one write, one fsync: a torn pair would otherwise be re-run and
            # duplicate the attempts that did land.
            blob = "".join(json.dumps(r) + "\n" for r in rows)
            with open(args.out, "a") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            n_ok = sum(bool(r["correct"]) for r in rows)
            print(f"  {pair[0]['id']:4} task {pair[1]['task_id']:>3}: {n_ok}/{len(rows)} "
                  f"correct, ${sum(r['usd'] for r in rows):.3f}, run total "
                  f"${client.spend():.2f}", flush=True)
        return {"rows": len(rows)}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _ in as_completed([ex.submit(work, p) for p in todo]):
            pass
    print(f"\nshard {args.shard} finished in {(time.time()-t0)/3600:.1f} h, "
          f"spent ${client.spend()}", flush=True)


if __name__ == "__main__":
    main()
