"""Appendix A.10 analysis: the paper's Section 5.3-5.4 analyses on the AIME log, with the production helpers.

Definitions follow the paper exactly (Algorithm 1, Eq. 3, finite-sample form of Eq. 1, LOAO strata,
within-pair permutation null). Only complete pairs (10 attempts, every verdict defined) are used.
CIs: 95% cluster bootstrap over tasks (each AIME problem is a cluster; all four agents' pairs on a
problem move together), 4,000 draws, seed 7. Permutation nulls: 1,000 draws, seed 11.

Usage: python3 -P analyze.py --log log/attempts.jsonl --judged log/judged.jsonl --out results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "code")))
import assay_metrics as M  # noqa: E402

K = 10
VERIFIERS = ["v_format", "v_same", "v_cross"]
NAMES = {"v_format": "format check (free)", "v_same": "same-family judge", "v_cross": "cross-family judge"}


def load(log, judged, fix="log/judged_fix.jsonl", use_followup=True):
    """Pairs with 10 attempts. Verdicts from the main judge pass, with unreadable ones replaced by the
    re-taken verdicts (rejudge_missing.py). The LOAO key is computed on every complete pair (gold labels
    exist for all), the analysis uses the pairs whose 20 verdicts are all defined (as the paper does)."""
    J = {}
    for line in open(judged):
        d = json.loads(line)
        J[(d["agent"], d["task"], d["attempt"])] = {"same": d["score_same"], "cross": d["score_cross"],
                                                    "v_same": d["v_same"], "v_cross": d["v_cross"]}
    n_fixed = {"roomy": 0, "followup": 0, "still_missing": 0}
    if os.path.exists(fix):
        for line in open(fix):
            d = json.loads(line)
            k = (d["agent"], d["task"], d["attempt"])
            if d["score"] is None or (d["step"] == "followup" and not use_followup):
                n_fixed["still_missing"] += 1
                continue
            n_fixed[d["step"]] += 1
            J[k][d["role"]] = d["score"]
            J[k]["v_" + d["role"]] = d["score"] >= 50
    pairs = defaultdict(dict)
    for line in open(log):
        r = json.loads(line)
        pairs[(r["agent"], r["task"])][r["attempt"]] = (r, J[(r["agent"], r["task"], r["attempt"])])
    keys_all = sorted((k for k, v in pairs.items() if len(v) == K), key=lambda k: (k[0], k[1]))
    C_all = np.array([[pairs[k][a][0]["correct"] for a in range(1, K + 1)] for k in keys_all], bool)
    key_all = M.loao_stratifier_key(C_all, np.array([k[1] for k in keys_all]))
    ok = np.array([all(pairs[k][a][1]["same"] is not None and pairs[k][a][1]["cross"] is not None
                       for a in range(1, K + 1)) for k in keys_all])
    keys = [k for k, o in zip(keys_all, ok) if o]
    C = C_all[ok]
    V = {"v_format": np.array([[pairs[k][a][0]["v_format"] for a in range(1, K + 1)] for k in keys], bool),
         "v_same": np.array([[pairs[k][a][1]["v_same"] for a in range(1, K + 1)] for k in keys], bool),
         "v_cross": np.array([[pairs[k][a][1]["v_cross"] for a in range(1, K + 1)] for k in keys], bool)}
    agents = np.array([k[0] for k in keys])
    tasks = np.array([k[1] for k in keys])
    info = {"n_complete_pairs": len(keys_all), "n_analysis_pairs": len(keys), "verdict_fixes": n_fixed}
    return keys, C, V, agents, tasks, key_all[ok], info


def forfeiture(C, A):
    real = M._replay_many(A, K).sum()
    ref = M._replay_many(A & C, K).sum()
    return 1.0 - real / ref


def predicted(C, A):
    n = C.shape[1]
    eq = M.expected_attempts_unbiased(A.sum(1), n, K).sum()
    er = M.expected_attempts_unbiased((A & C).sum(1), n, K).sum()
    return 1.0 - eq / er


def cluster_boot(fn, tasks, idx, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    ut = np.unique(tasks[idx])
    by = {t: idx[tasks[idx] == t] for t in ut}
    vals = []
    for _ in range(n):
        pick = rng.choice(ut, len(ut), replace=True)
        sel = np.concatenate([by[t] for t in pick])
        v = fn(sel)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def rates(C, A):
    return float(A[C].mean()) if C.any() else float("nan"), float(A[~C].mean()) if (~C).any() else float("nan")


def strata_of(key, idx, n=5):
    order = idx[np.argsort(key[idx], kind="stable")]
    return np.array_split(order, n)


def order_test(C, V, key, idx, n_sim=1000, seed=11):
    sub = {v: V[v][idx] for v in VERIFIERS}
    cells = M.e4_cells(C[idx], sub, 5, K, key[idx], "perpair", "same")
    ep = M.e4_endpoints(cells)
    null = M.e4_null_permutation(C[idx], sub, 5, K, key[idx], n_sim=n_sim, seed=seed,
                                 estimator="perpair", split="same", return_draws=True)
    d = np.array(null["paired_diff_draws"])
    p = float((np.abs(d - d.mean()) >= abs(ep["paired_diff"] - d.mean())).mean())
    return {"paired_diff": ep["paired_diff"], "slope": ep["ols_slope"], "n_cells": ep["n_cells"],
            "null_ci": null["paired_diff_null_ci"], "p_two_sided": p,
            "cells": dict(zip(cells["cells"], zip(map(float, cells["measured"]), map(float, cells["predicted"]))))}


def heldout_attempts(C, V, idx):
    """Predict each pair from attempts 1-5 only, score on attempts 6-10 (K = 5)."""
    out = {}
    for v in VERIFIERS:
        A = V[v][idx]
        c = C[idx]
        a1, c1 = A[:, :5], c[:, :5]
        a2, c2 = A[:, 5:], c[:, 5:]
        eq = M.expected_attempts_unbiased(a1.sum(1), 5, 5).sum()
        er = M.expected_attempts_unbiased((a1 & c1).sum(1), 5, 5).sum()
        pred = 1 - eq / er
        meas = 1 - M._replay_many(a2, 5).sum() / M._replay_many(a2 & c2, 5).sum()
        out[v] = {"measured_6to10": float(meas), "predicted_from_1to5": float(pred)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="log/attempts.jsonl")
    ap.add_argument("--judged", default="log/judged.jsonl")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument("--no-followup", action="store_true", help="treat follow-up verdicts as missing")
    ap.add_argument("--min-number", type=int, default=0, help="keep AIME problems numbered >= this")
    a = ap.parse_args()
    keys, C, V, agents, tasks, key, info = load(a.log, a.judged, use_followup=not a.no_followup)
    if a.min_number:
        keep = np.array([int(t.split("-")[-1]) >= a.min_number for t in tasks])
        keys = [k for k, o in zip(keys, keep) if o]
        C, agents, tasks, key = C[keep], agents[keep], tasks[keep], key[keep]
        V = {v: V[v][keep] for v in V}
        info["min_number"] = a.min_number
    R = {"load": info, "n_pairs": len(keys), "n_tasks": int(len(np.unique(tasks))), "n_attempts": int(C.size),
         "pairs_per_agent": {g: int((agents == g).sum()) for g in sorted(set(agents))},
         "solve_rate": float(C.mean()),
         "solve_rate_by_agent": {g: float(C[agents == g].mean()) for g in sorted(set(agents))},
         "pairs_never_solved": int((~C.any(1)).sum())}
    groups = {"indep": np.where(np.isin(agents, ["m1", "m3"]))[0],
              "history": np.where(np.isin(agents, ["m2", "m4"]))[0],
              "all": np.arange(len(keys))}
    for v in VERIFIERS:
        R[f"rates_{v}"] = {}
        for g in ["m1", "m2", "m3", "m4"]:
            i = agents == g
            eta, al = rates(C[i], V[v][i])
            R[f"rates_{v}"][g] = {"eta": eta, "alpha": al}
        eta, al = rates(C, V[v])
        R[f"rates_{v}"]["all"] = {"eta": eta, "alpha": al, "margin": eta - al}
    for gname, idx in groups.items():
        G = {}
        for v in VERIFIERS:
            meas = forfeiture(C[idx], V[v][idx])
            pred = predicted(C[idx], V[v][idx])
            ci = cluster_boot(lambda s: forfeiture(C[s], V[v][s]), tasks, idx)
            st = strata_of(key, idx)
            sw = [float(forfeiture(C[s], V[v][s])) for s in st]
            sp = [float(predicted(C[s], V[v][s])) for s in st]
            solve = [float(C[s].mean()) for s in st]
            slope_m = float(np.polyfit(solve, sw, 1)[0])
            slope_p = float(np.polyfit(solve, sp, 1)[0])
            gap_ci = cluster_boot(lambda s_: forfeiture(C[s_], V[v][s_]) - predicted(C[s_], V[v][s_]), tasks, idx, n=2000)
            G[v] = {"forfeiture": float(meas), "ci": ci, "predicted": float(pred), "gap": float(meas - pred), "gap_ci": gap_ci,
                    "strata_measured": sw, "strata_predicted": sp, "strata_solve": solve,
                    "slope_measured": slope_m, "slope_predicted": slope_p,
                    "hardest_minus_easiest": sw[0] - sw[-1]}
            G[v]["hardest_minus_easiest_ci"] = cluster_boot(
                lambda s: (lambda st2: forfeiture(C[st2[0]], V[v][st2[0]]) - forfeiture(C[st2[-1]], V[v][st2[-1]]))(
                    np.array_split(s[np.argsort(key[s], kind="stable")], 5)), tasks, idx, n=1000)
        G["order_test"] = order_test(C, V, key, idx, n_sim=a.nsim)
        if gname != "all":
            G["heldout_attempts"] = heldout_attempts(C, V, idx)
        R[gname] = G
    # lag-1 autocorrelation of correctness within pairs, by scaffold (history should be negative)
    for gname in ["indep", "history"]:
        idx = groups[gname]
        c = C[idx].astype(float)
        mix = (c.mean(1) > 0) & (c.mean(1) < 1)
        x = c[mix]
        xc = x - x.mean(1, keepdims=True)
        ac = float((xc[:, :-1] * xc[:, 1:]).sum() / (xc ** 2).sum())
        R[f"lag1_autocorr_{gname}"] = {"value": ac, "n_mixed_pairs": int(mix.sum()),
                                       "null_under_exchangeability": float(-1 / (K - 1))}
        # P(correct at attempt j | all earlier wrong) vs pair mean: does history help after failures?
        R[f"p_correct_by_attempt_{gname}"] = [float(C[idx][:, j].mean()) for j in range(K)]
    json.dump(R, open(a.out, "w"), indent=1)
    # short printout
    print(json.dumps({k: R[k] for k in ["n_pairs", "n_tasks", "n_attempts", "solve_rate", "solve_rate_by_agent", "pairs_never_solved"]}, indent=1))
    for v in VERIFIERS:
        print(v, {g: {kk: round(vv, 3) for kk, vv in d.items()} for g, d in R[f"rates_{v}"].items()})
    for gname in ["indep", "history"]:
        G = R[gname]
        print(f"== {gname}")
        for v in VERIFIERS:
            g = G[v]
            print(f"  {v}: W={g['forfeiture']:.3f} {np.round(g['ci'],3)} pred={g['predicted']:.3f} "
                  f"strata={np.round(g['strata_measured'],2)} slope {g['slope_measured']:.2f} vs {g['slope_predicted']:.2f}")
        ot = G["order_test"]
        print(f"  order test: diff {ot['paired_diff']:+.4f} null {np.round(ot['null_ci'],4)} p={ot['p_two_sided']:.3f} slope {ot['slope']:.2f}")
        print("  heldout:", {v: {k: round(x, 3) for k, x in d.items()} for v, d in G["heldout_attempts"].items()})
        print("  lag1:", R[f"lag1_autocorr_{gname}"], "p by attempt", np.round(R[f"p_correct_by_attempt_{gname}"], 3))


if __name__ == "__main__":
    main()
