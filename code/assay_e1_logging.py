"""
assay_e1_logging.py -- E1, the logging pass. The only step that costs money.

    python3 assay_e1_logging.py --config ../configs/default.yaml

You supply an AgentAdapter. Everything else is handled: seeding, the
unconditional N attempts, the label-free verifier bits, the manifest, and
resumption after a crash.

TWO RULES THIS FILE ENFORCES
  1. All N attempts run UNCONDITIONALLY. Stopping at the first accept freezes
     one stopping rule into the data and makes E3-E5 impossible without paying
     for the whole run again.
  2. Gold correctness is written to the log but is never passed to a verifier.
     assay_verifiers.assert_label_free is called on every verifier input.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assay_verifiers as V
from assay_pipeline import load_config


class AgentAdapter:
    """IMPLEMENT THIS. One method, called once per attempt.

    Must be deterministic given `seed`, or re-runs are not reproducible.
    Must NOT see the reference output.
    """
    def __init__(self, agent_cfg: dict):
        self.cfg = agent_cfg

    def attempt(self, task_spec: dict, seed: int) -> V.Attempt:
        raise NotImplementedError(
            "Implement AgentAdapter.attempt for your agent framework. It must "
            "return an assay_verifiers.Attempt built only from what the agent "
            "saw: the task instruction, its program, whether the program ran, "
            "and the files it produced. Never the reference output."
        )


class Evaluator:
    """IMPLEMENT THIS. The benchmark's own automatic correctness check.

    This is the ONLY place gold output is read. Its result is written to the
    log for offline characterization and is never handed to a verifier.
    """
    def is_correct(self, task_spec: dict, attempt: V.Attempt) -> bool:
        raise NotImplementedError("Wire this to the benchmark's evaluator.")


def attempt_seed(base: int, agent: str, task: str, j: int) -> int:
    h = hashlib.sha256(f"{agent}|{task}|{j}".encode()).hexdigest()
    return (base + int(h[:8], 16)) % (2**31 - 1)


def manifest(cfg) -> dict:
    def git(*a):
        try:
            return subprocess.check_output(a, text=True).strip()
        except Exception:
            return None
    return {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": cfg,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "numpy": __import__("numpy").__version__,
        "analysis_code_commit": git("git", "rev-parse", "HEAD"),
        "NOTE": ("Record the benchmark commit, every model string, and the date "
                 "of each hosted call. Hosted endpoints change under a fixed name, "
                 "so a model string alone does not pin behaviour."),
    }


def run(cfg, tasks, adapters, evaluator):
    out_path = cfg["logging"]["out"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):                       # resume after a crash
        for line in open(out_path):
            if line.strip():
                r = json.loads(line)
                done.add((r["agent"], r["task"], r["attempt"]))
        print(f"resuming: {len(done)} attempts already logged")
    N = cfg["logging"]["attempts_per_pair"]
    base = cfg["logging"]["seed_base"]
    tol = cfg["verifiers"]["agreement_tolerance"]
    with open(out_path, "a") as fh:
        for ag_cfg in cfg["agents"]:
            ad = adapters[ag_cfg["id"]]
            for task_id, spec in tasks.items():
                pending = [j for j in range(1, N + 1)
                           if (ag_cfg["id"], task_id, j) not in done]
                if not pending:
                    continue
                batch = []
                for j in range(1, N + 1):              # RULE 1: unconditional
                    batch.append(ad.attempt(spec, attempt_seed(base, ag_cfg["id"], task_id, j)))
                for j, a in enumerate(batch, 1):
                    if (ag_cfg["id"], task_id, j) in done:
                        continue
                    rec_for_verifier = {"program": a.program, "executed": a.executed,
                                        "outputs": a.outputs}
                    V.assert_label_free(rec_for_verifier)   # RULE 2
                    bits = V.evaluate_all(a, batch, tol)
                    fh.write(json.dumps({
                        "agent": ag_cfg["id"], "task": task_id, "attempt": j,
                        "correct": bool(evaluator.is_correct(spec, a)),
                        "cost_tokens": int(a.cost_tokens),
                        "seed": attempt_seed(base, ag_cfg["id"], task_id, j),
                        "verifiers": bits}) + "\n")
                    fh.flush()
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    with open(os.path.join(cfg["outputs"]["results_dir"], "e1_manifest.json"), "w") as fh:
        json.dump(manifest(cfg), fh, indent=2, default=str)
    raise SystemExit(
        "AgentAdapter and Evaluator are not implemented.\n"
        "Fill them in for your agent framework and benchmark, then call run().\n"
        "A manifest has been written to results/e1_manifest.json so the run's\n"
        "provenance is recorded before any model is called."
    )


if __name__ == "__main__":
    main()
