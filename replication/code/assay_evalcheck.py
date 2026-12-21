"""Can we GRADE this task, whatever the agent does?

The reference-solution check answers "does the reference approach run here".
That is not the question the experiment needs. A task is only dead weight if we
cannot turn an answer into a label -- and grading runs in the same container, so
it can fail for the same environment reasons.

The test: take the benchmark's OWN stored reference output, put it where the
agent's answer would go, and run the benchmark's eval script unchanged. A task
that grades a perfect answer as correct is a task we can measure. One that
raises on an import is one we cannot, whatever the agents do.

This also checks the direction nothing else does: that a right answer is scored
right. An eval path that silently returns False for everything would look
exactly like very hard tasks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assay_sab_adapter as A          # noqa: E402
from assay_sandbox import Sandbox      # noqa: E402

GOLD_RE = re.compile(r"[\"']([^\"']*gold_results/[^\"']+)[\"']")


def check_one(task, sandbox, ws_root, grader_env, timeout):
    tid = task["task_id"]
    rec = {"task": tid, "eval_script": task["eval_script_name"],
           "output_fname": task["output_fname"]}
    esrc = os.path.join(sandbox.benchmark_dir, "eval_programs", task["eval_script_name"])
    try:
        src_text = open(esrc).read()
    except OSError as exc:
        rec.update(gradable=False, error=f"eval script unreadable: {exc}")
        return rec
    golds = GOLD_RE.findall(src_text)
    rec["gold_files"] = golds

    ws = os.path.join(ws_root, f"eval_{tid}")
    try:
        w = sandbox.make_workspace(ws, "pass\n", "dummy",
                                   dataset_folder=os.path.basename(
                                       (task.get("dataset_path") or "").rstrip("/")))
        # the reference output, standing in for a perfect agent answer
        staged = []
        dest = os.path.join(w, task["output_fname"])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        for g in golds:
            gp = os.path.join(sandbox.benchmark_dir,
                              g.split("benchmark/", 1)[-1] if g.startswith("benchmark/") else g)
            if not os.path.isfile(gp):
                continue
            if not staged:                       # the first is the answer itself
                shutil.copyfile(gp, dest)
                staged.append(os.path.basename(gp))
        rec["staged_as_answer"] = staged
        if not staged:
            rec.update(gradable=None, error="no gold_results file this script reads")
            return rec

        # The eval script does `from gpt4_visual_judge import ...`; the benchmark
        # ships that module and we substitute our own, byte-identical prompt over
        # a different transport. Same substitution the real evaluator makes.
        shutil.copyfile(
            os.path.join(os.path.dirname(os.path.abspath(A.__file__)), "assay_sab_grader.py"),
            os.path.join(w, "gpt4_visual_judge.py"))
        script = ("python - <<'ASSAYEOF'\n"
                  + (A.EVAL_RUNNER % {"script": task["eval_script_name"]})
                  + "\nASSAYEOF")
        r = sandbox.run_command(w, script, timeout=timeout, env=grader_env,
                                writable_benchmark=False)
        out = {}
        rp = os.path.join(w, "_eval_result.json")
        if os.path.isfile(rp):
            try:
                out = json.load(open(rp))
            except Exception:
                pass
        err = (out.get("error") or "")
        rec.update(exit_code=r.get("exit_code"),
                   success=out.get("success"),
                   gradable=("ImportError" not in err and "ModuleNotFoundError" not in err
                             and out != {}),
                   perfect_answer_scored_correct=(out.get("success") == 1),
                   error=err[-700:] if err else None,
                   log=str(out.get("log") or "")[:200])
    except Exception as exc:                     # noqa: BLE001
        rec.update(gradable=False, error=f"{type(exc).__name__}: {exc}")
    finally:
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
    ap.add_argument("--task-ids", default=None)
    ap.add_argument("--writable-datasets", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--grader-model", default="openai/gpt-4o-2024-05-13")
    ap.add_argument("--grader-provider", default="openai")
    ap.add_argument("--key-path", default=os.path.expanduser("~/.openrouter_key"))
    args = ap.parse_args()

    tasks = A.load_tasks(revision=args.revision,
                         task_ids=(args.task_ids.split(",") if args.task_ids else None))
    print(f"{len(tasks)} tasks", flush=True)

    sandbox = Sandbox(backend=args.backend, image=args.image,
                      benchmark_dir=args.benchmark, site_dir=args.site_dir,
                      pip_cache=os.path.join(args.ws_root, "pipcache"),
                      writable_datasets=(args.writable_datasets.split(",")
                                         if args.writable_datasets else None))
    key = open(args.key_path).read().strip()
    grader_env = {"OPENAI_API_KEY": key,
                  "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
                  "ASSAY_GRADER_MODEL": args.grader_model,
                  "ASSAY_GRADER_PROVIDER": args.grader_provider,
                  "ASSAY_GRADER_SAMPLES": "3",
                  "ASSAY_GRADER_REASONING": "off",
                  "ASSAY_PIP_INSTALL": "0"}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(check_one, t, sandbox, args.ws_root, grader_env, args.timeout)
                for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            rows.append(rec)
            flag = ("GRADES  " if rec.get("perfect_answer_scored_correct")
                    else "runs    " if rec.get("gradable")
                    else "NO      ")
            print(f"  {flag} task {rec['task']:>3}  success={rec.get('success')}  "
                  f"{(rec.get('error') or '')[:90]}", flush=True)
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    ok = [r for r in rows if r.get("perfect_answer_scored_correct")]
    runs = [r for r in rows if r.get("gradable")]
    print(f"\n{len(runs)}/{len(rows)} eval scripts run in this container")
    print(f"{len(ok)}/{len(rows)} score the benchmark's own reference output as CORRECT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
