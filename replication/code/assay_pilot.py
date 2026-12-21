"""
assay_pilot.py -- power check for YOUR portfolio, BEFORE paying for E1.

    python3 assay_pilot.py --tasks 102 --agents 4 --attempts 10

Plants a log in which the withdrawal identity holds exactly, then runs the
REAL E4 analysis path over it: leave-one-agent-out binning, verifiers crossed
with strata, and the conditional null the pipeline uses. Reports the smallest
paired difference the design could detect, and how often a true identity is
mistaken for a violation.

NOTHING HERE IS A RESULT. Every number is simulated from assumed rates.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from assay_metrics import (  # noqa: E402
    e4_cells, e4_endpoints, e4_null_conditional, loao_stratifier_key,
)

DEFAULT_ALPHAS = [0.03, 0.08, 0.15, 0.30, 0.45, 0.60]


def run(tasks, agents, attempts, strata, eta, alphas, reps, n_sim, seed):
    mult = np.linspace(0.75, 1.35, agents)
    pair_task = np.concatenate([np.arange(tasks) for _ in range(agents)])
    mdes, rejects, obs_all = [], 0, []
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        tp = np.clip(rng.beta(1.3, 4.0, tasks), 0.01, 0.95)
        p = np.clip(np.concatenate([tp * m for m in mult]), 0.005, 0.98)
        correct = rng.random((len(p), attempts)) < p[:, None]
        checks = {f"v{i}": (rng.random((len(p), attempts)) < np.where(correct, eta, a))
                  for i, a in enumerate(alphas)}
        key = loao_stratifier_key(correct, pair_task)
        obs = e4_endpoints(e4_cells(correct, checks, strata, attempts, key))["paired_diff"]
        null = e4_null_conditional(correct, checks, strata, attempts, key,
                                   n_sim=n_sim, seed=seed + 1000 + r)
        lo, hi = null["paired_diff_null_ci"]
        mdes.append(null["mde_paired_diff_80pct"])
        rejects += not (lo <= obs <= hi)
        obs_all.append(obs)
    return float(np.mean(mdes)), rejects, reps, float(np.mean(obs_all))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=102)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--strata", type=int, default=5)
    ap.add_argument("--eta", type=float, default=0.85)
    ap.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args()

    mde, rej, reps, obs = run(a.tasks, a.agents, a.attempts, a.strata,
                              a.eta, a.alphas, a.reps, a.sims, a.seed)
    pairs = a.tasks * a.agents
    print(f"design           : {a.agents} agents x {a.tasks} tasks x {a.attempts} "
          f"attempts = {pairs} pairs, {len(a.alphas)} verifiers x {a.strata} strata")
    print(f"binning          : leave-one-agent-out (pre-registered)")
    print(f"null             : conditional on observed correctness")
    print(f"minimum detectable paired difference (80% power): {mde:.4f}")
    print(f"false 'violation' on a planted-true identity    : {rej}/{reps}")
    print(f"mean observed endpoint when the identity is true: {obs:+.4f}")
    print()
    print("Rerun with YOUR real task count before spending anything on E1.")
    if mde > 0.06:
        print("WARNING: this design cannot resolve a plausible effect. Add agents,")
        print("tasks or verifiers before paying for the logging pass.")


if __name__ == "__main__":
    main()
