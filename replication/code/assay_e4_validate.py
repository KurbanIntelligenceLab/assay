"""Size and power of the E4 test on logs as heterogeneous as the real one.

C14 validated the E4 null only on logs where eta and alpha are the same for
every pair. The real log is nothing like that: per-task alpha has sd ~0.28 on a
mean ~0.26 -- it runs from near 0 to near 1 across tasks. On such logs the
pre-registered test (pooled plug-in estimator + parametric conditional null)
calls a TRUE identity a violation every time.

Heterogeneity across pairs is not a violation of the identity: the capped
identity holds pair by pair, for whatever (p, eta, alpha) each pair has. What
violates it is order within a pair -- a verifier that grows laxer with each
attempt (the paper's own Limitations name this), accepts that cluster. So the
planted violation here is alpha drifting with attempt index, mean preserved.

Rows: which estimator, which null, which log, how often the test says
"violation". Size should sit near 5%; power should be high.
"""
from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from assay_metrics import (e4_cells, e4_endpoints, e4_null_conditional,  # noqa: E402
                           e4_null_permutation, loao_stratifier_key)

A, T, K, S = 4, 102, 10, 5
MULT = (0.75, 1.0, 1.10, 1.35)


def beta_ms(rng, mean, sd, size):
    v = min(sd ** 2, mean * (1 - mean) * 0.97)
    k = mean * (1 - mean) / v - 1
    return rng.beta(max(mean * k, 0.05), max((1 - mean) * k, 0.05), size)


def plant(rng, hetero: bool, drift: float = 0.0):
    tp = np.clip(rng.beta(1.6, 3.2, T), 0.01, 0.95)
    p = np.clip(np.concatenate([tp * m for m in MULT]), 0.005, 0.98)
    task = np.concatenate([np.arange(T)] * A)
    correct = rng.random((A * T, K)) < p[:, None]
    # attempt-index multiplier on the false-accept rate, mean 1 across j
    j = np.arange(K)
    ramp = 1.0 + drift * (j - (K - 1) / 2) / ((K - 1) / 2)
    spec = {  # name: (eta mean, eta sd, alpha mean, alpha sd), as measured
        "v1": (1.00, 0.00, 0.70, 0.29), "v2": (1.00, 0.00, 0.68, 0.30),
        "v4": (0.47, 0.30, 0.26, 0.27), "v5": (0.49, 0.30, 0.26, 0.27)}
    checks = {}
    for name, (em, es, am, asd) in spec.items():
        if hetero:
            eta_t = np.ones(T) if es == 0 else beta_ms(rng, em, es, T)
            alp_t = beta_ms(rng, am, asd, T)
        else:
            eta_t, alp_t = np.full(T, em), np.full(T, am)
        eta = eta_t[task][:, None]
        alp = np.clip(alp_t[task][:, None] * ramp[None, :], 0.0, 1.0)
        checks[name] = rng.random(correct.shape) < np.where(correct, eta, alp)
    checks["v6"] = checks["v2"] | checks["v5"]
    return correct, checks, task


def refuted(correct, checks, task, null_kind, estimator, seed, n_sim=200, split="halves"):
    key = loao_stratifier_key(correct, task)
    obs = e4_endpoints(e4_cells(correct, checks, S, K, key, estimator, split))
    if "paired_diff" not in obs:
        return None, None
    if null_kind == "permutation":
        n = e4_null_permutation(correct, checks, S, K, key, n_sim=n_sim, seed=seed,
                                estimator=estimator, split=split)
    else:
        n = e4_null_conditional(correct, checks, S, K, key, n_sim=n_sim, seed=seed,
                                estimator=estimator)
    lo, hi = n["paired_diff_null_ci"]
    return (not (lo <= obs["paired_diff"] <= hi)), obs["paired_diff"]


RESULTS = []


def run(label, hetero, drift, null_kind, estimator, reps, base_seed, split="halves"):
    hits, vals = 0, []
    for r in range(reps):
        rng = np.random.default_rng(base_seed + r)
        c, ch, t = plant(rng, hetero, drift)
        out, v = refuted(c, ch, t, null_kind, estimator, seed=base_seed + 7 * r, split=split)
        if out is None:
            continue
        hits += int(out)
        vals.append(v)
    print("  %-46s %2d/%-2d  (%3.0f%%)   mean endpoint %+.4f"
          % (label, hits, reps, 100 * hits / reps, float(np.mean(vals))), flush=True)
    RESULTS.append({"label": label.strip(), "heterogeneous": hetero, "drift": drift,
                    "null": null_kind, "estimator": estimator, "split": split, "refuted": hits,
                    "reps": reps, "rate": hits / reps,
                    "mean_endpoint": float(np.mean(vals))})
    return hits, reps


if __name__ == "__main__":
    R0 = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    R1 = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    print("IDENTITY HOLDS (size -- should be near 5%)")
    run("homogeneous  | per-pair + permutation", False, 0.0, "permutation", "perpair", R0, 1000)
    run("heterogeneous| per-pair + permutation", True, 0.0, "permutation", "perpair", R0, 2000)
    run("heterogeneous| per-pair + conditional", True, 0.0, "conditional", "perpair", R0, 3000)
    run("heterogeneous| pooled   + permutation", True, 0.0, "permutation", "pooled", R0, 4000)
    run("heterogeneous| pooled   + conditional  (AS SHIPPED)", True, 0.0,
        "conditional", "pooled", R0, 5000)
    # measured and predicted on the SAME pairs (the halves are not needed once
    # the null is the permutation null; see e4_cells)
    run("homogeneous  | per-pair + permutation, same pairs", False, 0.0, "permutation", "perpair", R0, 1000, "same")
    run("heterogeneous| per-pair + permutation, same pairs", True, 0.0, "permutation", "perpair", R0, 2000, "same")
    print()
    print("IDENTITY VIOLATED: alpha drifts with attempt index (power -- should be high)")
    run("drift 0.5    | per-pair + permutation", True, 0.5, "permutation", "perpair", R1, 6000)
    run("drift 0.3    | per-pair + permutation", True, 0.3, "permutation", "perpair", R1, 7000)
    run("drift 0.5    | pooled   + permutation", True, 0.5, "permutation", "pooled", R1, 8000)
    run("drift 0.5    | per-pair + permutation, same pairs", True, 0.5, "permutation", "perpair", R1, 6000, "same")
    run("drift 0.3    | per-pair + permutation, same pairs", True, 0.3, "permutation", "perpair", R1, 7000, "same")
    if len(sys.argv) > 3:
        import json
        with open(sys.argv[3], "w") as fh:
            json.dump({"size_reps": R0, "power_reps": R1, "rows": RESULTS}, fh, indent=1)
        print("wrote", sys.argv[3])
