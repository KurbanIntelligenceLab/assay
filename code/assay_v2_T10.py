#!/usr/bin/env python3
"""T10 (REDFLAGS C2): which predictor does the production E4 forfeiture test use,
and does the choice between the exact finite-sample predictor and the plug-in
matter?

Exact (finite-sample) predictor for a pair with m accepting attempts among N:
    E_hat(m; N, K) = sum_{i=0}^{K-1} C(N-m, i) / C(N, i)
(expected capped first-accept time over random orders of the pair's N attempts).
Plug-in predictor: E(m/N, K) with E(x, K) = (1 - (1-x)^K) / x, E(0, K) = K.

Cell statistic (identical to assay_metrics.e4_cells, split "same"):
    measured  = 1 - mean(replayed first-accept time under the check)
                  / mean(replayed first-accept time under check AND correct)
    predicted = 1 - sum_pairs E_pred(m_q) / sum_pairs E_pred(m_r)
    paired_diff = mean over the 25 cells (5 checks x 5 strata) of measured - predicted

Read-only use of the production code (code/assay_pipeline.py,
code/assay_metrics.py), the logs and the stored results. Writes only
results_v2/T10/.

Run from the project root:
    python3 code/assay_v2_T10.py            # full run (or verify an existing complete result)
    python3 code/assay_v2_T10.py --force    # recompute everything
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import time
from fractions import Fraction
from math import comb

sys.dont_write_bytecode = True          # never drop __pycache__ into read-only trees
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))

import numpy as np                      # noqa: E402
import assay_pipeline as P              # noqa: E402
import assay_metrics as M               # noqa: E402

OUT = os.path.join(ROOT, "results_v2", "T10")
RESULT = os.path.join(OUT, "result.json")
AUDIT = os.path.join(ROOT, "code", "assay_e4_audit.py")
TOL = 1e-9
LOGS = [  # (label, config, is_primary)
    ("e11FI", "configs/production/e11FI.yaml", True),
    ("default", "configs/production/default.yaml", False),
    ("e11F", "configs/production/e11F.yaml", False),
]

T0 = time.time()
RES: dict = {}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


SAVE_ENABLED = [True]


def save(status="partial"):
    if not SAVE_ENABLED[0]:
        return
    RES["status"] = status
    RES["runtime_seconds"] = time.time() - T0
    os.makedirs(OUT, exist_ok=True)
    tmp = RESULT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(RES, fh, indent=1, default=_jsonable)
    os.replace(tmp, RESULT)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def grep_line(path, pattern, start=1):
    """1-based line number of the first line >= start matching regex pattern."""
    with open(path) as fh:
        for i, line in enumerate(fh, 1):
            if i >= start and re.search(pattern, line):
                return i, line.rstrip("\n")
    return None, None


def close(a, b, tol=TOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(a.shape == b.shape and np.all(np.abs(a - b) <= tol + 1e-12 * np.abs(b)))


# ------------------------------------------------------------------ step 1 --
def code_references():
    """file:line of every step between the config and the predictor."""
    pm, mm = "code/assay_pipeline.py", "code/assay_metrics.py"
    refs = {}

    def ref(tag, path, pat, start=1):
        ln, txt = grep_line(path, pat, start)
        refs[tag] = {"file": path, "line": ln, "text": txt.strip() if txt else None}
        return ln

    s = ref("pipeline.stage_e4", pm, r"^def stage_e4\(")
    ref("pipeline.stage_e4.estimator_from_config", pm, r'est = cfg\["analysis"\]\.get\("e4_estimator"', s)
    ref("pipeline.stage_e4.split_from_config", pm, r'split = cfg\["analysis"\]\.get\("e4_split"', s)
    ref("pipeline.stage_e4.pair_set_intersection", pm, r'pairs = sorted\(common\)', s)
    ref("pipeline.stage_e4.stratifier_key", pm, r'key = stratifier\(cfg, rows, pairs, K\)', s)
    ref("pipeline.stage_e4.cells_call", pm, r'cells = e4_cells\(corr, checks, S, K, key, est, split\)', s)
    ref("pipeline.stage_e4.endpoints_call", pm, r'obs = e4_endpoints\(cells\)', s)
    ref("pipeline.stage_e4.null_call", pm, r'return e4_null_permutation\(c, chk, S, K, k', s)
    t = ref("pipeline.stage_e4table", pm, r"^def stage_e4table\(")
    ref("pipeline.stage_e4table.bootstrap_call", pm, r'cluster_bootstrap\(pairs, pub, stat, bs\["resamples"\]', t)
    ref("pipeline.stratifier", pm, r"^def stratifier\(")
    ref("pipeline.cluster_bootstrap_p", pm, r"^def cluster_bootstrap_p\(")
    c = ref("metrics.e4_cells", mm, r"^def e4_cells\(")
    ref("metrics.e4_cells.stable_sort_strata", mm, r'order = np\.argsort\(np\.asarray\(strat_key', c)
    ref("metrics.e4_cells.split_same", mm, r'h1, h2 = \(st\[0::2\], st\[1::2\]\) if split == "halves" else \(st, st\)', c)
    ref("metrics.e4_cells.measured_real", mm, r'real = _replay_many\(acc\[h1\], cap\)\.mean\(\)', c)
    ref("metrics.e4_cells.measured_ref", mm, r'ref = _replay_many\(acc\[h1\] & correct\[h1\], cap\)\.mean\(\)', c)
    ref("metrics.e4_cells.perpair_branch", mm, r'elif estimator == "perpair":', c)
    ref("metrics.e4_cells.perpair_eq", mm, r'eq = expected_attempts_unbiased\(s_q, n, cap\)\.sum\(\)', c)
    ref("metrics.e4_cells.perpair_er", mm, r'er = expected_attempts_unbiased\(s_r, n, cap\)\.sum\(\)', c)
    ref("metrics.e4_cells.perpair_w_pred", mm, r'w_pred = float\(1\.0 - eq / er\)', c)
    ref("metrics.e4_cells.measured_append", mm, r'meas\.append\(1\.0 - real / ref\)', c)
    ref("metrics.expected_attempts_unbiased", mm, r"^def expected_attempts_unbiased\(")
    ref("metrics._unbiased_E_table", mm, r"^def _unbiased_E_table\(")
    ref("metrics._unbiased_E_table.formula", mm, r"sum\(comb\(n - k, j\) / comb\(n, j\) for j in range\(cap\)\)")
    ref("metrics.expected_attempts_plugin_form", mm, r"^def expected_attempts\(")
    ref("metrics.e4_endpoints", mm, r"^def e4_endpoints\(")
    n = ref("metrics.e4_null_permutation", mm, r"^def e4_null_permutation\(")
    ref("metrics.e4_null_permutation.perm", mm, r"perm = np\.argsort\(rng\.random\(\(P, N\)\), axis=1\)", n)
    ref("metrics._replay_many", mm, r"^def _replay_many\(")
    for cf in ("configs/production/e11FI.yaml", "configs/production/default.yaml", "configs/production/e11F.yaml"):
        ref(f"{cf}:e4_estimator", cf, r"^\s*e4_estimator:")
        ref(f"{cf}:e4_split", cf, r"^\s*e4_split:")
        ref(f"{cf}:e4_null", cf, r"^\s*e4_null:")
        ref(f"{cf}:pair_set", cf, r"^\s*pair_set:")
        ref(f"{cf}:stratifier", cf, r"^\s*stratifier:")
    return refs


def exact_E_fraction(m, N, K):
    """Combinatorial formula sum_{i<K} C(N-m,i)/C(N,i), exact rational."""
    return sum(Fraction(comb(N - m, i), comb(N, i)) for i in range(K))


def brute_force_E(m, N, K):
    """Expected min(first-accept position, K) over all C(N,m) equally likely
    placements of the m accepting attempts among N (random order); exact."""
    if m == 0:
        return Fraction(K)
    tot, cnt = Fraction(0), 0
    for pos in itertools.combinations(range(N), m):
        tot += min(pos[0] + 1, K)
        cnt += 1
    return tot / cnt


def verify_predictor_table(N=10, caps=(3, 5, 10)):
    out = {"N": N, "caps": list(caps), "rows": [], "max_abs_diff_vs_formula": 0.0,
           "max_abs_diff_vs_bruteforce": 0.0}
    for K in caps:
        prod = M.expected_attempts_unbiased(np.arange(N + 1), N, K)
        for m in range(N + 1):
            f = exact_E_fraction(m, N, K)
            b = brute_force_E(m, N, K)
            assert f == b, (m, K, f, b)
            plug = float(M.expected_attempts(np.array([m / N]), K)[0])
            d_f = abs(float(prod[m]) - float(f))
            out["max_abs_diff_vs_formula"] = max(out["max_abs_diff_vs_formula"], d_f)
            out["max_abs_diff_vs_bruteforce"] = max(out["max_abs_diff_vs_bruteforce"],
                                                    abs(float(prod[m]) - float(b)))
            out["rows"].append({"K": K, "m": m, "production_expected_attempts_unbiased": float(prod[m]),
                                "formula_exact_rational": str(f), "formula_float": float(f),
                                "plugin_E_m_over_N": plug, "plugin_minus_exact": plug - float(f)})
    out["agrees"] = out["max_abs_diff_vs_formula"] < 1e-12 and out["max_abs_diff_vs_bruteforce"] < 1e-12
    assert out["agrees"], out
    return out


# ------------------------------------------------------------------ inputs --
def inputs_as_stage_e4(cfg, rows):
    """Verbatim the pair-set / array construction of assay_pipeline.stage_e4."""
    K = cfg["analysis"]["persistence_limit"]
    vs = list(cfg["verifiers"]["enabled"])
    mode = cfg["analysis"].get("pair_set", "strict")
    per_verifier = {v: P.as_arrays(rows, v, K) for v in vs}
    sets = {v: set(per_verifier[v][0]) for v in vs}
    common = set.intersection(*sets.values())
    dropped = {v: sorted(sets[v] - common) for v in vs if sets[v] - common}
    if any(sets[v] != common for v in vs):
        assert mode == "intersection"
        pairs = sorted(common)
        keep = {v: [i for i, k in enumerate(per_verifier[v][0]) if k in common] for v in vs}
        corr = per_verifier[vs[0]][1][keep[vs[0]]]
        checks = {v: per_verifier[v][2][keep[v]] for v in vs}
    else:
        pairs = per_verifier[vs[0]][0]
        corr = per_verifier[vs[0]][1]
        checks = {v: per_verifier[v][2] for v in vs}
    key = P.stratifier(cfg, rows, pairs, K)
    n_logged = len(set().union(*sets.values()))
    dropped_pairs = sorted({k for d in dropped.values() for k in d})
    return pairs, corr, checks, key, n_logged, dropped_pairs


# -------------------------------------------------------- cell statistics --
def cells_both(corr, checks, S, K, key):
    """e4_cells(split='same') re-implemented with BOTH predictors on identical
    strata and identical measurement. Returns names, measured, pred_exact,
    pred_plugin (arrays in the same cell order as assay_metrics.e4_cells)."""
    order = np.argsort(np.asarray(key, dtype=float), kind="stable")
    strata = np.array_split(order, S)
    n = corr.shape[1]
    names, meas, pe, pp = [], [], [], []
    for cname, acc in checks.items():
        for si, st in enumerate(strata):
            if len(st) < 2:
                continue
            a, c = acc[st], corr[st]
            real = M._replay_many(a, K).mean()
            ref = M._replay_many(a & c, K).mean()
            if ref <= 0:
                continue
            s_q = a.sum(1)
            s_r = (a & c).sum(1)
            eq_x = M.expected_attempts_unbiased(s_q, n, K).sum()
            er_x = M.expected_attempts_unbiased(s_r, n, K).sum()
            eq_p = M.expected_attempts(s_q / n, K).sum()
            er_p = M.expected_attempts(s_r / n, K).sum()
            w_x = float(1.0 - eq_x / er_x)
            w_p = float(1.0 - eq_p / er_p)
            if not (np.isfinite(w_x) and np.isfinite(w_p)):
                continue
            names.append(f"{cname}|s{si}")
            meas.append(1.0 - real / ref)
            pe.append(w_x)
            pp.append(w_p)
    return {"cells": names, "measured": np.array(meas),
            "pred_exact": np.array(pe), "pred_plugin": np.array(pp)}


def endpoint(meas, pred):
    x, y = np.asarray(pred), np.asarray(meas)
    X = np.vstack([x, np.ones(len(x))]).T
    slope, intercept = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"n_cells": int(len(x)), "paired_diff": float(np.mean(y - x)),
            "ols_slope": float(slope), "ols_intercept": float(intercept)}


def per_check(names, meas, pred, checks):
    out = {}
    names = np.array(names)
    for v in checks:
        m = np.array([nm.split("|")[0] == v for nm in names])
        out[v] = float(np.mean(meas[m] - pred[m])) if m.any() else float("nan")
    return out


def null_both(corr, checks, S, K, key, n_sim, seed, ci_level=0.95):
    """Within-pair permutation null for BOTH predictors, with the RNG stream of
    assay_metrics.e4_null_permutation (same seed -> same permutations)."""
    rng = np.random.default_rng(seed)
    names = list(checks)
    Pn, N = corr.shape
    rows_ = np.arange(Pn)[:, None]
    d_x, d_p, sl_x, sl_p = [], [], [], []
    pc_x = {v: [] for v in names}
    pc_p = {v: [] for v in names}
    for _ in range(n_sim):
        perm = np.argsort(rng.random((Pn, N)), axis=1)
        c = corr[rows_, perm]
        chk = {v: checks[v][rows_, perm] for v in names}
        cb = cells_both(c, chk, S, K, key)
        if len(cb["cells"]) < 3:
            continue
        ex, pl = endpoint(cb["measured"], cb["pred_exact"]), endpoint(cb["measured"], cb["pred_plugin"])
        d_x.append(ex["paired_diff"]); d_p.append(pl["paired_diff"])
        sl_x.append(ex["ols_slope"]); sl_p.append(pl["ols_slope"])
        for v, val in per_check(cb["cells"], cb["measured"], cb["pred_exact"], names).items():
            pc_x[v].append(val)
        for v, val in per_check(cb["cells"], cb["measured"], cb["pred_plugin"], names).items():
            pc_p[v].append(val)
    tail = (1.0 - float(ci_level)) / 2.0

    def summ(d):
        d = np.asarray(d)
        return {"mean": float(d.mean()), "sd": float(d.std()),
                "ci": [float(np.quantile(d, tail)), float(np.quantile(d, 1.0 - tail))],
                "n_sim": int(len(d))}
    return {"exact": {"paired_diff": summ(d_x), "ols_slope": summ(sl_x),
                      "per_check": {v: summ(pc_x[v]) for v in names}},
            "plugin": {"paired_diff": summ(d_p), "ols_slope": summ(sl_p),
                       "per_check": {v: summ(pc_p[v]) for v in names}},
            "_draws_exact": np.asarray(d_x), "_draws_plugin": np.asarray(d_p)}


def bootstrap_both(pairs, pub, corr, checks, S, K, key, n_boot, seed, split, est):
    """One publication-clustered bootstrap (assay_pipeline.cluster_bootstrap_p,
    same seed/resamples as stage_e4table). The scalar handed to the production
    routine is the production exact statistic (M.e4_cells); the plug-in and the
    difference on the SAME resamples are stashed alongside."""
    stash = {"plugin": [], "diff": [], "exact_mine": [],
             "pc_exact": {v: [] for v in checks}, "pc_plugin": {v: [] for v in checks}}
    max_dev = [0.0]

    def stat(idx):
        sub = {v: a[idx] for v, a in checks.items()}
        x = M.e4_endpoints(M.e4_cells(corr[idx], sub, S, K, key[idx], est, split)).get(
            "paired_diff", float("nan"))
        cb = cells_both(corr[idx], sub, S, K, key[idx])
        xm = float(np.mean(cb["measured"] - cb["pred_exact"]))
        xp = float(np.mean(cb["measured"] - cb["pred_plugin"]))
        pcx = per_check(cb["cells"], cb["measured"], cb["pred_exact"], checks)
        pcp = per_check(cb["cells"], cb["measured"], cb["pred_plugin"], checks)
        # everything computed; stash atomically so lists stay aligned with `out`
        max_dev[0] = max(max_dev[0], abs(xm - x))
        stash["exact_mine"].append(xm); stash["plugin"].append(xp); stash["diff"].append(xp - x)
        for v in checks:
            stash["pc_exact"][v].append(pcx[v]); stash["pc_plugin"][v].append(pcp[v])
        return x

    mean_x, lo_x, hi_x, p_x = P.cluster_bootstrap_p(pairs, pub, stat, n_boot, seed)

    def ci(a):
        a = np.asarray(a, float)
        f = a[np.isfinite(a)]
        p = float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))) if len(f) else float("nan")
        return {"mean": float(np.nanmean(a)), "ci": [float(np.nanquantile(a, .025)),
                                                     float(np.nanquantile(a, .975))],
                "sign_p": p}
    return {"n_boot_requested": n_boot, "n_boot_ok": len(stash["plugin"]), "seed": seed,
            "exact": {"mean": mean_x, "ci": [lo_x, hi_x], "sign_p": p_x},
            "plugin": ci(stash["plugin"]),
            "plugin_minus_exact": ci(stash["diff"]),
            "per_check_exact": {v: ci(stash["pc_exact"][v]) for v in checks},
            "per_check_plugin": {v: ci(stash["pc_plugin"][v]) for v in checks},
            "max_abs_dev_reimpl_vs_production_exact": max_dev[0]}


# ------------------------------------------------------------ per log ------
def analyse_log(label, cfg_path, primary, n_boot):
    t0 = time.time()
    cfg = P.load_config(cfg_path)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    an = cfg["analysis"]
    K, S = an["persistence_limit"], an["strata"]
    est, split = an.get("e4_estimator", "perpair"), an.get("e4_split", "halves")
    nc, bs = an["null_calibration"], an["bootstrap"]
    rd = cfg["outputs"]["results_dir"]
    e4 = json.load(open(os.path.join(rd, "e4.json")))
    e4t = json.load(open(os.path.join(rd, "e4table.json")))
    out = {"config": cfg_path, "log": cfg["logging"]["out"], "log_sha256": sha256(cfg["logging"]["out"]),
           "n_rows": len(rows), "K": K, "strata": S, "estimator_config": est, "split_config": split,
           "e4_null_config": an.get("e4_null"), "pair_set_config": an.get("pair_set"),
           "stratifier_config": an.get("stratifier"),
           "stored": {"e4_json": os.path.join(rd, "e4.json"),
                      "e4table_json": os.path.join(rd, "e4table.json"),
                      "e4_estimator": e4.get("estimator"), "e4_split": e4.get("split"),
                      "e4_null_mode": e4.get("null_mode"),
                      "e4table_estimator": e4t.get("estimator"), "e4table_split": e4t.get("split")}}
    assert est == "perpair" and split == "same", (est, split)
    assert e4.get("estimator") == "perpair" and e4.get("split") == "same"

    pairs, corr, checks, key, n_logged, dropped = inputs_as_stage_e4(cfg, rows)
    p2, c2, ch2, k2 = P._crossed_inputs(cfg, rows)
    assert p2 == pairs and np.array_equal(c2, corr) and np.array_equal(k2, key)
    assert all(np.array_equal(ch2[v], checks[v]) for v in checks)
    out["n_pairs"] = len(pairs)
    out["n_pairs_logged"] = n_logged
    out["dropped_pairs"] = [list(p) for p in dropped]
    out["n_clusters"] = len({pub[t] for _, t in pairs})
    assert len(pairs) == e4["pair_set"]["n_pairs_analysed"] == e4t["n_pairs"]

    # ---- validation: production path reproduces stored numbers ----------
    cells_prod = M.e4_cells(corr, checks, S, K, key, est, split)
    obs_prod = M.e4_endpoints(cells_prod)
    null_prod = M.e4_null_permutation(corr, checks, S, K, key, n_sim=nc["simulations"],
                                      seed=nc["seed"], estimator=est, split=split,
                                      return_draws=True)
    val = {
        "observed_paired_diff": {"recomputed": obs_prod["paired_diff"],
                                 "stored": e4["observed"]["paired_diff"],
                                 "abs_diff": abs(obs_prod["paired_diff"] - e4["observed"]["paired_diff"])},
        "observed_ols_slope": {"recomputed": obs_prod["ols_slope"], "stored": e4["observed"]["ols_slope"],
                               "abs_diff": abs(obs_prod["ols_slope"] - e4["observed"]["ols_slope"])},
        "null_paired_diff_ci": {"recomputed": null_prod["paired_diff_null_ci"],
                                "stored": e4["null"]["paired_diff_null_ci"],
                                "abs_diff": float(np.max(np.abs(np.subtract(
                                    null_prod["paired_diff_null_ci"], e4["null"]["paired_diff_null_ci"]))))},
        "null_paired_diff_mean": {"recomputed": null_prod["paired_diff_null_mean"],
                                  "stored": e4["null"]["paired_diff_null_mean"],
                                  "abs_diff": abs(null_prod["paired_diff_null_mean"]
                                                  - e4["null"]["paired_diff_null_mean"])},
        "e4table_per_check_paired_diff": {},
    }
    ok = (close(obs_prod["paired_diff"], e4["observed"]["paired_diff"])
          and close(obs_prod["ols_slope"], e4["observed"]["ols_slope"])
          and close(null_prod["paired_diff_null_ci"], e4["null"]["paired_diff_null_ci"])
          and close(null_prod["paired_diff_null_mean"], e4["null"]["paired_diff_null_mean"]))
    # re-implementation with both predictors must equal production on the exact side
    cb = cells_both(corr, checks, S, K, key)
    same_cells = (cb["cells"] == cells_prod["cells"])
    dev_pred = float(np.max(np.abs(cb["pred_exact"] - cells_prod["predicted"])))
    dev_meas = float(np.max(np.abs(cb["measured"] - cells_prod["measured"])))
    val["reimplementation_vs_M_e4_cells"] = {"same_cell_names": same_cells,
                                             "max_abs_diff_predicted": dev_pred,
                                             "max_abs_diff_measured": dev_meas}
    ok = ok and same_cells and dev_pred < 1e-12 and dev_meas < 1e-12
    nb = null_both(corr, checks, S, K, key, nc["simulations"], nc["seed"])
    dev_draws = float(np.max(np.abs(nb["_draws_exact"] - np.asarray(null_prod["paired_diff_draws"]))))
    val["reimplementation_null_draws_vs_M_e4_null_permutation"] = {
        "n_draws": int(len(nb["_draws_exact"])), "max_abs_diff": dev_draws}
    ok = ok and dev_draws < 1e-12 and len(nb["_draws_exact"]) == len(null_prod["paired_diff_draws"])
    pc_ex = per_check(cb["cells"], cb["measured"], cb["pred_exact"], checks)
    for v in checks:
        st_pd = e4t["per_check"][v]["paired_diff"]
        st_nci = e4t["per_check"][v]["null_ci"]
        val["e4table_per_check_paired_diff"][v] = {
            "recomputed": pc_ex[v], "stored": st_pd, "abs_diff": abs(pc_ex[v] - st_pd),
            "null_ci_recomputed": nb["exact"]["per_check"][v]["ci"], "null_ci_stored": st_nci,
            "null_ci_abs_diff": float(np.max(np.abs(np.subtract(nb["exact"]["per_check"][v]["ci"], st_nci))))}
        ok = ok and close(pc_ex[v], st_pd) and close(nb["exact"]["per_check"][v]["ci"], st_nci)
    val["all_agree_within_1e-9"] = bool(ok)
    out["validation"] = val
    if not ok:
        out["STOP"] = "stored production numbers not reproduced; see validation"
        return out
    log(f"{label}: validation OK (paired_diff {obs_prod['paired_diff']!r}, null CI "
        f"{null_prod['paired_diff_null_ci']})")

    # ---- the two predictors ----------------------------------------------
    ex = endpoint(cb["measured"], cb["pred_exact"])
    pl = endpoint(cb["measured"], cb["pred_plugin"])
    pc_pl = per_check(cb["cells"], cb["measured"], cb["pred_plugin"], checks)
    shift_cells = cb["pred_exact"] - cb["pred_plugin"]
    null_shift = nb["_draws_plugin"] - nb["_draws_exact"]
    out["cells"] = [{"cell": nm, "measured": float(m), "pred_exact": float(a), "pred_plugin": float(b)}
                    for nm, m, a, b in zip(cb["cells"], cb["measured"], cb["pred_exact"], cb["pred_plugin"])]
    out["exact"] = {"predictor": "sum_{i<K} C(N-m,i)/C(N,i) (M.expected_attempts_unbiased) -- PRODUCTION",
                    **ex, "null": nb["exact"],
                    "consistent_with_null": bool(nb["exact"]["paired_diff"]["ci"][0] <= ex["paired_diff"]
                                                 <= nb["exact"]["paired_diff"]["ci"][1]),
                    "per_check_paired_diff": pc_ex,
                    "per_check_consistent_with_null": {
                        v: bool(nb["exact"]["per_check"][v]["ci"][0] <= pc_ex[v] <= nb["exact"]["per_check"][v]["ci"][1])
                        for v in checks}}
    out["plugin"] = {"predictor": "E(m/N, K) = (1-(1-m/N)^K)/(m/N), E(0,K)=K (M.expected_attempts)",
                     **pl, "null": nb["plugin"],
                     "consistent_with_null": bool(nb["plugin"]["paired_diff"]["ci"][0] <= pl["paired_diff"]
                                                  <= nb["plugin"]["paired_diff"]["ci"][1]),
                     "per_check_paired_diff": pc_pl,
                     "per_check_consistent_with_null": {
                         v: bool(nb["plugin"]["per_check"][v]["ci"][0] <= pc_pl[v] <= nb["plugin"]["per_check"][v]["ci"][1])
                         for v in checks}}
    out["plugin_minus_exact"] = {
        "paired_diff": pl["paired_diff"] - ex["paired_diff"],
        "equals_mean_cell_prediction_gap": float(np.mean(shift_cells)),
        "per_check": {v: pc_pl[v] - pc_ex[v] for v in checks},
        "null_ci_lo": nb["plugin"]["paired_diff"]["ci"][0] - nb["exact"]["paired_diff"]["ci"][0],
        "null_ci_hi": nb["plugin"]["paired_diff"]["ci"][1] - nb["exact"]["paired_diff"]["ci"][1],
        "null_draw_shift_min": float(null_shift.min()), "null_draw_shift_max": float(null_shift.max()),
        "null_draw_shift_is_constant": bool(np.ptp(null_shift) < 1e-12),
        "note": ("Both predictors depend only on each pair's counts, which every within-pair "
                 "permutation preserves, and the strata are fixed by the key; so the plug-in "
                 "moves the observed statistic and every null draw by the same constant. The "
                 "verdict against the permutation null is therefore identical for the two "
                 "predictors; only the location relative to 0 (and the bootstrap CI) moves."),
    }
    # Where the two predictors coincide: m = 0 (both K) and m = N (both 1).
    Nn = corr.shape[1]
    diag = {}
    ext_q = ext_r = tot = 0
    for v in checks:
        s_q, s_r = checks[v].sum(1), (checks[v] & corr).sum(1)
        eq_q, eq_r = np.isin(s_q, (0, Nn)), np.isin(s_r, (0, Nn))
        diag[v] = {"frac_pairs_m_q_in_0_or_N": float(eq_q.mean()),
                   "frac_pairs_m_r_in_0_or_N": float(eq_r.mean())}
        ext_q += int(eq_q.sum()); ext_r += int(eq_r.sum()); tot += len(s_q)
    out["predictor_coincidence"] = {
        "per_check": diag, "all_checks_frac_m_q_in_0_or_N": ext_q / tot,
        "all_checks_frac_m_r_in_0_or_N": ext_r / tot,
        "note": "at m=0 and m=N the plug-in equals the exact predictor; only interior m contribute to the gap"}
    out["observed_minus_null_mean"] = {
        "exact": ex["paired_diff"] - nb["exact"]["paired_diff"]["mean"],
        "plugin": pl["paired_diff"] - nb["plugin"]["paired_diff"]["mean"]}
    RES.setdefault("logs", {})[label] = out
    save()
    log(f"{label}: exact {ex['paired_diff']:+.6f} plugin {pl['paired_diff']:+.6f}; null done")

    # ---- bootstrap -------------------------------------------------------
    if n_boot:
        tb = time.time()
        b = bootstrap_both(pairs, pub, corr, checks, S, K, key, n_boot, bs["seed"], split, est)
        b["seconds"] = time.time() - tb
        if n_boot == bs["resamples"]:
            st_ci = e4t["pooled"]["paired_diff_ci"]
            b["validation_vs_e4table_pooled_ci"] = {
                "recomputed": b["exact"]["ci"], "stored": st_ci,
                "abs_diff": float(np.max(np.abs(np.subtract(b["exact"]["ci"], st_ci)))),
                "agrees": close(b["exact"]["ci"], st_ci)}
            b["validation_vs_e4table_per_check_ci"] = {
                v: {"recomputed": b["per_check_exact"][v]["ci"], "stored": e4t["per_check"][v]["paired_diff_ci"],
                    "agrees": close(b["per_check_exact"][v]["ci"], e4t["per_check"][v]["paired_diff_ci"])}
                for v in checks}
        out["bootstrap"] = b
        out["exact"]["bootstrap_ci"] = b["exact"]["ci"]
        out["plugin"]["bootstrap_ci"] = b["plugin"]["ci"]
        out["plugin_minus_exact"]["bootstrap_ci"] = b["plugin_minus_exact"]["ci"]
        save()
        log(f"{label}: bootstrap {n_boot} done in {b['seconds']:.1f}s; exact CI {b['exact']['ci']}, "
            f"plugin CI {b['plugin']['ci']}")
    out["seconds"] = time.time() - t0
    out["_arrays"] = (pairs, corr, checks, key, cfg, rows)
    return out


# ------------------------------------------------------------ audit --------
def load_audit_module():
    spec = importlib.util.spec_from_file_location("assay_e4_audit_ro", AUDIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_audit_stdout(txt):
    num = r"([+-]?\d+\.\d+)"
    o = {}
    m = re.search(r"revised \(exact predictor\): " + num + r"\s+null \[" + num + r", " + num + r"\]", txt)
    if m:
        o["revised_exact"] = float(m.group(1)); o["revised_null_ci"] = [float(m.group(2)), float(m.group(3))]
    m = re.search(r"plug-in predictor \(biased at small N\): " + num, txt)
    if m:
        o["revised_plugin"] = float(m.group(1))
    m = re.search(r"planned: " + num + r"\s+null \[" + num + r", " + num + r"\]", txt)
    if m:
        o["planned"] = float(m.group(1)); o["planned_null_ci"] = [float(m.group(2)), float(m.group(3))]
    m = re.search(r"pairs (\d+), attempts/pair (\d+)", txt)
    if m:
        o["pairs"] = int(m.group(1)); o["attempts_per_pair"] = int(m.group(2))
    return o


def run_audit_cli(log_path, tag):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t = time.time()
    r = subprocess.run([sys.executable, AUDIT, "--log", log_path], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    txt = (f"$ python3 code/assay_e4_audit.py --log {os.path.relpath(log_path, ROOT)}\n"
           f"# exit code {r.returncode}, {time.time() - t:.1f}s\n# --- stdout ---\n{r.stdout}"
           f"# --- stderr ---\n{r.stderr}")
    fn = os.path.join(OUT, f"audit_stdout_{tag}.txt")
    with open(fn, "w") as fh:
        fh.write(txt)
    return {"command": f"python3 code/assay_e4_audit.py --log {os.path.relpath(log_path, ROOT)}",
            "exit_code": r.returncode, "saved_to": os.path.relpath(fn, ROOT),
            "stderr_last_line": r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "",
            "parsed": parse_audit_stdout(r.stdout)}


def audit_crosscheck(prim):
    pairs, corr, checks, key, cfg, rows = prim["_arrays"]
    K, S = cfg["analysis"]["persistence_limit"], cfg["analysis"]["strata"]
    nc = cfg["analysis"]["null_calibration"]
    out = {"script": "code/assay_e4_audit.py (read only)",
           "script_sha256": sha256(AUDIT),
           "argparse": "--selftest | --calibrate | --log PATH (run_on_log: K=10, seed=0, n=300)"}
    # (a) as instructed, on the raw primary log
    out["cli_raw_log"] = run_audit_cli(cfg["logging"]["out"], "e11FI_raw")
    log(f"audit CLI on raw log: exit {out['cli_raw_log']['exit_code']} "
        f"{out['cli_raw_log']['stderr_last_line'][:120]}")
    # (b) on the production pair set (a slim copy of the log restricted to the
    # pairs stage_e4 analyses, i.e. without the pairs whose judge bit is undefined)
    keep = set(pairs)
    slim = os.path.join(OUT, "audit_input_e11FI_intersection.jsonl")
    with open(slim, "w") as fh:
        for r in rows:
            if (r["agent"], r["task"]) in keep:
                fh.write(json.dumps({k: r[k] for k in ("agent", "task", "attempt", "correct", "verifiers")}) + "\n")
    out["cli_intersection_log"] = run_audit_cli(slim, "e11FI_intersection")
    out["cli_intersection_log"]["input"] = os.path.relpath(slim, ROOT)
    out["cli_intersection_log"]["input_note"] = ("rows of results_e11FI/attempts.jsonl for the "
                                                 f"{len(pairs)} pairs stage_e4 analyses; fields agent, task, "
                                                 "attempt, correct, verifiers only")
    log(f"audit CLI on intersection log: {out['cli_intersection_log']['parsed']}")
    # (c) in-process: audit functions on the production arrays, to attribute differences
    A = load_audit_module()
    names = list(checks)
    ag_ids = sorted({p[0] for p in pairs}); tk_ids = sorted({p[1] for p in pairs})
    agent = np.array([ag_ids.index(p[0]) for p in pairs]); task = np.array([tk_ids.index(p[1]) for p in pairs])
    key_audit = A.loao_key(corr, agent, task)
    st_prod = np.array_split(np.argsort(key, kind="stable"), S)
    st_aud = np.array_split(np.argsort(key_audit, kind="stable"), S)
    lab_prod = np.empty(len(pairs), int); lab_aud = np.empty(len(pairs), int)
    for i, s in enumerate(st_prod):
        lab_prod[s] = i
    for i, s in enumerate(st_aud):
        lab_aud[s] = i
    ex_prod = prim["exact"]["paired_diff"]; pl_prod = prim["plugin"]["paired_diff"]
    a_ex_pk = A.revised_endpoint(corr, checks, key, K, S, "exact")
    a_pl_pk = A.revised_endpoint(corr, checks, key, K, S, "plugin")
    a_ex_ak = A.revised_endpoint(corr, checks, key_audit, K, S, "exact")
    a_pl_ak = A.revised_endpoint(corr, checks, key_audit, K, S, "plugin")
    null_pk11 = A.revised_null(np.random.default_rng(nc["seed"]), corr, checks, key, K, S, nc["simulations"], "exact")
    null_ak0 = A.revised_null(np.random.default_rng(0), corr, checks, key_audit, K, S, 300, "exact")
    null_pk0 = A.revised_null(np.random.default_rng(0), corr, checks, key, K, S, 300, "exact")
    out["in_process"] = {
        "audit_exact_on_production_key": a_ex_pk, "production_exact": ex_prod,
        "abs_diff_exact": abs(a_ex_pk - ex_prod),
        "audit_plugin_on_production_key": a_pl_pk, "t10_plugin": pl_prod,
        "abs_diff_plugin": abs(a_pl_pk - pl_prod),
        "audit_null_ci_production_key_seed11": [float(x) for x in null_pk11],
        "production_null_ci": prim["exact"]["null"]["paired_diff"]["ci"],
        "abs_diff_null_ci_seed11": float(np.max(np.abs(np.asarray(null_pk11) - prim["exact"]["null"]["paired_diff"]["ci"]))),
        "audit_null_ci_production_key_seed0": [float(x) for x in null_pk0],
        "key_differences": {
            "n_pairs_key_differs": int(np.sum(np.abs(key_audit - key) > 1e-12)),
            "max_abs_key_diff": float(np.max(np.abs(key_audit - key))),
            "n_pairs_stratum_differs": int(np.sum(lab_prod != lab_aud)),
            "why": ("production stratifier (assay_pipeline.stratifier) averages the other agents' "
                    "success over ALL logged pairs of the task, including pairs dropped from the "
                    "intersection; the audit's loao_key averages over the analysed pairs only"),
        },
        "audit_exact_on_audit_key": a_ex_ak, "audit_plugin_on_audit_key": a_pl_ak,
        "audit_null_ci_audit_key_seed0": [float(x) for x in null_ak0],
    }
    e4 = json.load(open(os.path.join(cfg["outputs"]["results_dir"], "e4.json")))
    a_plan_pk = A.planned_endpoint(corr, checks, key, K, S)
    a_plan_ak = A.planned_endpoint(corr, checks, key_audit, K, S)
    out["in_process"]["planned_on_production_key"] = a_plan_pk
    out["in_process"]["planned_on_audit_key"] = a_plan_ak
    out["in_process"]["production_as_preregistered_paired_diff"] = e4["as_preregistered"]["paired_diff"]
    out["in_process"]["abs_diff_planned_production_key"] = abs(a_plan_pk - e4["as_preregistered"]["paired_diff"])
    par = out["cli_intersection_log"]["parsed"]
    if "revised_exact" in par:
        out["in_process"]["cli_matches_in_process_audit_key"] = bool(
            abs(par["revised_exact"] - a_ex_ak) < 6e-5 and abs(par["revised_plugin"] - a_pl_ak) < 6e-5
            and np.max(np.abs(np.asarray(par["revised_null_ci"]) - null_ak0)) < 6e-5)
    ok = (out["in_process"]["abs_diff_exact"] < 1e-12 and out["in_process"]["abs_diff_plugin"] < 1e-12
          and out["in_process"]["abs_diff_null_ci_seed11"] < 1e-12)
    out["audit_reproduces_production_on_identical_inputs"] = bool(ok)
    return out


# ------------------------------------------------------------ verify mode --
def verify_existing():
    old = json.load(open(RESULT))
    SAVE_ENABLED[0] = False          # never overwrite the stored result in verify mode
    log("complete result.json found; verifying it (use --force to recompute)")
    chk = {}
    tab = verify_predictor_table()
    chk["predictor_table"] = tab["agrees"]
    for label, cfg_path, prim in LOGS:
        o = analyse_log(label, cfg_path, prim, n_boot=0)
        s = old["logs"][label]
        chk[label] = {
            "validation": o["validation"]["all_agree_within_1e-9"],
            "exact": close(o["exact"]["paired_diff"], s["exact"]["paired_diff"], 1e-12),
            "plugin": close(o["plugin"]["paired_diff"], s["plugin"]["paired_diff"], 1e-12),
            "exact_null": close(o["exact"]["null"]["paired_diff"]["ci"], s["exact"]["null"]["paired_diff"]["ci"], 1e-12),
            "plugin_null": close(o["plugin"]["null"]["paired_diff"]["ci"], s["plugin"]["null"]["paired_diff"]["ci"], 1e-12)}
    ok = all(v if isinstance(v, bool) else all(v.values()) for v in chk.values())
    with open(os.path.join(OUT, "verify.json"), "w") as fh:
        json.dump({"verified_at_runtime_s": time.time() - T0, "all_match": ok, "checks": chk}, fh, indent=1)
    log(f"verification {'PASSED' if ok else 'FAILED'}: {chk}")
    return 0 if ok else 1


# ------------------------------------------------------------ main ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute even if a complete result exists")
    ap.add_argument("--boot", type=int, default=None, help="bootstrap resamples (default: config, 10000)")
    ap.add_argument("--no-audit", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(RESULT) and not a.force:
        try:
            if json.load(open(RESULT)).get("status") == "complete":
                return verify_existing()
        except (json.JSONDecodeError, OSError):
            pass
    RES.clear()
    RES.update({
        "task": "T10 (REDFLAGS C2): which predictor does production E4 use, and does exact vs plug-in matter",
        "script": "code/assay_v2_T10.py", "command": "python3 code/assay_v2_T10.py",
        "numpy": np.__version__, "python": sys.version.split()[0],
        "sources_sha256": {f: sha256(f) for f in ("code/assay_pipeline.py", "code/assay_metrics.py",
                                                  "configs/production/e11FI.yaml", "configs/production/default.yaml",
                                                  "configs/production/e11F.yaml", "data/task_to_repository.json",
                                                  "results_e11FI/e4.json", "results_e11FI/e4table.json",
                                                  "results/e4.json", "results/e4table.json",
                                                  "results_e11F/e4.json", "results_e11F/e4table.json")},
        "definitions": {
            "exact_predictor": "E_hat(m;N,K) = sum_{i=0}^{K-1} C(N-m,i)/C(N,i); production M.expected_attempts_unbiased",
            "plugin_predictor": "E(m/N,K) = (1-(1-m/N)^K)/(m/N), E(0,K)=K; M.expected_attempts",
            "cell": "check x stratum; strata = 5 equal splits of the stable-sorted leave-one-agent-out key",
            "measured": "1 - mean replayed capped first-accept time (check) / same (check AND correct)",
            "predicted": "1 - sum_pairs E_pred(m_q) / sum_pairs E_pred(m_r); m_q = accepts, m_r = correct accepts, over all N=10 attempts",
            "paired_diff": "mean over cells of measured - predicted",
            "null": "within-pair permutation of attempt order, jointly across correctness and all checks; 300 sims, seed 11 (RNG stream of M.e4_null_permutation)",
            "bootstrap": "publication-clustered (30 repositories), P.cluster_bootstrap_p, 10000 resamples, seed 7; plug-in and difference on the same resamples",
        },
    })
    log("step 1: code references + predictor table")
    RES["step1_code_references"] = code_references()
    RES["step1_predictor_table"] = verify_predictor_table()
    save()

    results = {}
    for label, cfg_path, prim in LOGS:
        cfg = P.load_config(cfg_path)
        nb = a.boot if a.boot is not None else cfg["analysis"]["bootstrap"]["resamples"]
        log(f"log {label}: {cfg_path} (bootstrap {nb})")
        o = analyse_log(label, cfg_path, prim, nb)
        results[label] = o
        if "STOP" in o:
            RES.setdefault("logs", {})[label] = o
            save("stopped_validation_failed")
            log(f"STOP: {label} validation failed")
            return 2
        if prim:
            RES["validation"] = {"primary_log": label, **o["validation"],
                                 **({"bootstrap_pooled_ci": o["bootstrap"]["validation_vs_e4table_pooled_ci"]}
                                    if "bootstrap" in o and "validation_vs_e4table_pooled_ci" in o["bootstrap"] else {})}
        RES["logs"][label] = {k: v for k, v in o.items() if k != "_arrays"}
        save()
        if prim and not a.no_audit:
            log("step 4: audit cross-check")
            RES["step4_audit"] = audit_crosscheck(o)
            save()

    prim = RES["logs"]["e11FI"]
    RES["decision_gate"] = {
        "production_predictor": "exact finite-sample (M.expected_attempts_unbiased via e4_cells estimator='perpair')",
        "config_estimator_split": [prim["estimator_config"], prim["split_config"]],
        "production_uses_exact": bool(prim["estimator_config"] == "perpair"
                                      and RES["step1_predictor_table"]["agrees"]
                                      and prim["validation"]["all_agree_within_1e-9"]),
        "verdict_same_under_both_predictors_all_logs": bool(all(
            RES["logs"][l]["exact"]["consistent_with_null"] == RES["logs"][l]["plugin"]["consistent_with_null"]
            for l in RES["logs"])),
    }
    RES["decision_gate"]["verdict"] = ("C2 CLOSED: production uses the exact finite-sample predictor; the E4 "
                                       "result stands as reported" if RES["decision_gate"]["production_uses_exact"]
                                       else "C2 OPEN: production does not use the exact predictor")
    save("complete")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
