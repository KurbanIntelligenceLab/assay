"""Run the benchmark's own reference solutions in our container.

Why this exists. E1 is a one-shot, paid run. If our container is missing
something a task needs, every agent fails that task for a reason that has
nothing to do with the agents, and the analysis reads it as an impossible task
and feeds it into the difficulty strata E4b is built on. The gate found exactly
one such case (pandas dispatching to openpyxl) in the two tasks it happened to
touch.

The reference solutions are the sharpest available test: they are known-correct
programs, so anything that stops them is our environment, not the science. This
makes no model calls and no grader calls, so it costs nothing but compute, and
it says per task whether the environment can support a correct answer at all.

It runs a reference solution through exactly the path a solver program takes --
same workspace layout, same per-attempt installer, same datasets-only mount --
so what passes here is what an agent could have passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assay_sab_adapter as A          # noqa: E402
from assay_sandbox import Sandbox      # noqa: E402


def check_one(task: dict, sandbox: Sandbox, ws_root: str, timeout: int) -> dict:
    gold_path = os.path.join(sandbox.benchmark_dir, "gold_programs", task["gold_program_name"])
    rec = {"task": task["task_id"], "domain": task.get("domain"),
           "gold": task["gold_program_name"], "output_fname": task["output_fname"]}
    try:
        program = open(gold_path).read()
    except OSError as exc:
        rec.update(ran=False, wrote_output=False, error=f"gold program unreadable: {exc}")
        return rec

    ws = os.path.join(ws_root, f"gold_{task['task_id']}")
    t0 = time.time()
    try:
        folder = os.path.basename((task.get("dataset_path") or "").rstrip("/"))
        w = sandbox.make_workspace(ws, program, "gold_prog", dataset_folder=folder)
        run = sandbox.run_program(w, "gold_prog", timeout=timeout)
        out_dir = os.path.join(w, "pred_results")
        produced = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
        # The declared name is what the eval script will look for.
        wrote = any(os.path.basename(task["output_fname"]) == p for p in produced)
        reqs = ""
        rp = os.path.join(w, "instance_requirements.txt")
        if os.path.isfile(rp):
            reqs = " ".join(open(rp).read().split())
        rec.update(ran=(run.get("exit_code") == 0),
                   exit_code=run.get("exit_code"),
                   timed_out=bool(run.get("timed_out")),
                   wrote_output=bool(wrote),
                   produced=produced[:8],
                   installed=reqs,
                   stderr=(run.get("stderr") or "")[-2500:],
                   seconds=round(time.time() - t0, 1))
    except Exception as exc:                     # noqa: BLE001
        rec.update(ran=False, wrote_output=False, error=f"{type(exc).__name__}: {exc}",
                   seconds=round(time.time() - t0, 1))
    finally:
        import shutil
        if os.path.isdir(ws):
            shutil.rmtree(ws, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--site-dir", required=True)
    ap.add_argument("--backend", default="apptainer")
    ap.add_argument("--ws-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--memory", default="8g")
    ap.add_argument("--cpus", default="2")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--writable-datasets", default=None,
                    help="comma-separated dataset folders each attempt gets its "
                         "own copy of. Must match configs/default.yaml, or this "
                         "checks a container E1 will not run in.")
    ap.add_argument("--task-ids", default=None,
                    help="comma-separated task ids instead of the whole split, "
                         "for re-checking the ones that failed without paying "
                         "for the ninety that did not")
    args = ap.parse_args()

    tasks = A.load_tasks(revision=args.revision, limit=args.limit,
                         task_ids=(args.task_ids.split(",") if args.task_ids else None))
    print(f"{len(tasks)} tasks, {args.workers} workers", flush=True)

    sandbox = Sandbox(backend=args.backend, image=args.image,
                      benchmark_dir=args.benchmark, site_dir=args.site_dir,
                      memory=args.memory, cpus=args.cpus,
                      pip_cache=os.path.join(args.ws_root, "pipcache"),
                      writable_datasets=(args.writable_datasets.split(",")
                                         if args.writable_datasets else None))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done, fh_lock = 0, __import__("threading").Lock()
    with open(args.out, "w") as fh, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(check_one, t, sandbox, args.ws_root, args.timeout): t
                for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            with fh_lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                done += 1
            flag = "ok " if rec.get("wrote_output") else "BAD"
            print(f"  [{done:3d}/{len(tasks)}] {flag} task {rec['task']:>3} "
                  f"exit={rec.get('exit_code')} {rec.get('seconds')}s "
                  f"{rec.get('installed','')[:40]}", flush=True)

    rows = [json.loads(l) for l in open(args.out) if l.strip()]
    good = [r for r in rows if r.get("wrote_output")]
    print(f"\n{len(good)}/{len(rows)} reference solutions produced their declared output "
          f"in our container.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
