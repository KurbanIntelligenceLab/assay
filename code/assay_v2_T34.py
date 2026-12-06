#!/usr/bin/env python3
"""
assay_v2_T34.py -- T34: family correlation weighted by each pair's wrong attempts (Section 5.6).

    python3 code/assay_v2_T34.py            # from the supplement root

Section 5.6 correlates, across pairs, a pair's false-accept rate alpha_t with its
difficulty 1 - p_t (judge input F). A pair's alpha_t rests on its wrong attempts,
from 1 to 10, so pairs with one wrong attempt are as loud as pairs with ten. This
script reproduces the stored unweighted correlations exactly (results_e11F/e6.json),
then recomputes them with each pair weighted by its number of wrong attempts, with
the same repository bootstrap (draws and seed of configs/production/e11F.yaml).

Reads results_e11F/attempts.jsonl through configs/production/e11F.yaml; writes only
results_v2/T34/{result.json, summary.md}. Imports assay_pipeline read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_v2_T14 as T14  # noqa: E402

OUT = os.path.join(ROOT, "results_v2", "T34")
CONFIG = "configs/production/e11F.yaml"
STORED = "results_e11F/e6.json"
SAME, CROSS = "v4_judge_same_family", "v5_judge_cross_family"
TOL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wcorr(x, y, w):
    w = np.asarray(w, float); w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    cov = (w * (x - mx) * (y - my)).sum()
    sx = np.sqrt((w * (x - mx) ** 2).sum()); sy = np.sqrt((w * (y - my) ** 2).sum())
    return float(cov / (sx * sy)) if sx > 0 and sy > 0 else float("nan")


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cfg = P.load_config(CONFIG)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    K = cfg["analysis"]["persistence_limit"]; bs = cfg["analysis"]["bootstrap"]
    # identical construction to P.stage_e6
    arr = {v: P.as_arrays(rows, v, K) for v in (SAME, CROSS)}
    common = sorted(set(arr[SAME][0]) & set(arr[CROSS][0]))
    pos = {v: {k: i for i, k in enumerate(arr[v][0])} for v in (SAME, CROSS)}
    corr = arr[SAME][1][[pos[SAME][k] for k in common]]
    acc = {v: arr[v][2][[pos[v][k] for k in common]] for v in (SAME, CROSS)}

    def stats(idx, v, weighted):
        c, a = corr[idx], acc[v][idx]
        p_t = c.mean(1); wrong = (~c).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_t = np.where(wrong > 0, (a & ~c).sum(1) / wrong, np.nan)
        ok = np.isfinite(a_t)
        if not weighted:
            return P.verifier_correlation(p_t[ok], a_t[ok])["corr"]
        return wcorr(a_t[ok], 1.0 - p_t[ok], wrong[ok])

    stored = json.load(open(STORED))
    everything = np.arange(len(common))
    R = {"task": "T34 (wrong-attempt-weighted family correlation)",
         "command": "python3 code/assay_v2_T34.py", "status": "running",
         "inputs": {"config": CONFIG, "log_sha256": sha256(cfg["logging"]["out"]),
                    "stored_e6_sha256": sha256(STORED), "n_pairs": len(common),
                    "bootstrap": bs}}
    # validation: unweighted point estimates and CIs equal the stored ones
    val = 0.0
    for v in (SAME, CROSS):
        val = max(val, abs(stats(everything, v, False) - stored[v]["corr_alpha_vs_hardness"]))
        ci = P.cluster_bootstrap(common, pub, lambda i, v=v: stats(i, v, False), bs["resamples"], bs["seed"])[1:]
        val = max(val, *(abs(x - y) for x, y in zip(ci, stored[v]["corr_ci"])))
    dci = P.cluster_bootstrap_p(common, pub, lambda i: stats(i, SAME, False) - stats(i, CROSS, False),
                                bs["resamples"], bs["seed"])[1:3]
    val = max(val, abs(stats(everything, SAME, False) - stats(everything, CROSS, False) - stored["same_minus_cross"]["corr"]),
              *(abs(x - y) for x, y in zip(dci, stored["same_minus_cross"]["corr_ci"])))
    assert val < TOL, val
    R["validation"] = {"unweighted_reproduces_stored_e6_max_abs_diff": val}
    print(f"[{time.time()-t0:5.0f}s] validation passed", flush=True)

    res = {}
    for v in (SAME, CROSS):
        pt = stats(everything, v, True)
        ci = P.cluster_bootstrap(common, pub, lambda i, v=v: stats(i, v, True), bs["resamples"], bs["seed"])
        res[v] = {"unweighted": stored[v]["corr_alpha_vs_hardness"], "unweighted_ci": stored[v]["corr_ci"],
                  "weighted": pt, "weighted_ci": list(ci[1:])}
    dw = lambda i: stats(i, SAME, True) - stats(i, CROSS, True)
    bp = P.cluster_bootstrap_p(common, pub, dw, bs["resamples"], bs["seed"])
    res["same_minus_cross"] = {"unweighted": stored["same_minus_cross"]["corr"],
                               "unweighted_ci": stored["same_minus_cross"]["corr_ci"],
                               "weighted": dw(everything), "weighted_ci": list(bp[1:3]), "weighted_p": bp[3]}
    R["results"] = res
    R["note"] = ("Weight = the pair's number of wrong attempts (the denominator of its alpha_t); "
                 "pairs with no wrong attempt are excluded, as in stage_e6. Weighted Pearson.")
    R["status"] = "complete"; R["runtime_s"] = round(time.time() - t0, 1)
    T14.save_json(R, os.path.join(OUT, "result.json"))
    L = ["# T34 summary (H6)", ""]
    for k, r in res.items():
        L.append(f"- {k}: unweighted {r['unweighted']:.3f} {[round(x,3) for x in r['unweighted_ci']]}; "
                 f"weighted {r['weighted']:.3f} {[round(x,3) for x in r['weighted_ci']]}")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
