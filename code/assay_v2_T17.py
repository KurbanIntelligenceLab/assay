#!/usr/bin/env python3
"""T17 (REDFLAGS M8, m5, ledger P3-e): exclusions and label noise.

    python3 code/assay_v2_T17.py                 # run every part (cached), assemble
    python3 code/assay_v2_T17.py --jobs 8        # same, parts in parallel processes
    python3 code/assay_v2_T17.py --part NAME     # one part only (for detached runs)
    python3 code/assay_v2_T17.py --assemble      # only rebuild result.json/summary.md
    python3 code/assay_v2_T17.py --force         # recompute even if a part is cached

Reads (never writes) the canonical inputs; writes only results_v2/T17/.
Production analysis code (assay_pipeline.py, assay_metrics.py) is imported and
called unchanged; the only re-implemented logic is (a) the all-pairs E4 variant
(M8), built from M.e4_cells / M.e4_null_permutation line by line with a per-check
pair mask, validated on the 404-pair intersection against e4.json/e4table.json,
and (b) the scaffold contrast within judge model (P.stage_e11's nested
scaffold(), on the FI log), validated against results/e11.json.

Parts are cached as results_v2/T17/parts/<name>.json. A cached part is loaded,
not recomputed, unless --force; the assemble step re-checks every validation
against the stored canonical outputs each time it runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np  # noqa: E402
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402

OUT = "results_v2/T17"
PARTS_DIR = os.path.join(OUT, "parts")
SCRATCH = os.path.join(OUT, "scratch")
CFG_FI, CFG_F = "configs/production/e11FI.yaml", "configs/production/e11F.yaml"
ENABLED = ["v1_executes", "v2_schema", "v4_judge_same_family",
           "v5_judge_cross_family", "v6_schema_or_cross"]
V4, V5 = "v4_judge_same_family", "v5_judge_cross_family"
ABS_TOL, REL_TOL = 1e-9, 1e-12


# ------------------------------------------------------------------ utilities
def rt(obj):
    """JSON round trip with the production dump convention (default=float)."""
    return json.loads(json.dumps(obj, default=float))


def jload(path):
    with open(path) as fh:
        return json.load(fh)


def jsave(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    os.replace(tmp, path)


def compare(a, b, path="", out=None, stats=None):
    """Recursive comparison. Numbers agree if |a-b| < 1e-9 or rel < 1e-12."""
    if out is None:
        out, stats = [], {"n_numbers": 0, "max_abs_diff": 0.0}
    num = (int, float)
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, num) and isinstance(b, num):
        stats["n_numbers"] += 1
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            pass
        elif math.isnan(fa) or math.isnan(fb):
            out.append(f"{path}: {a!r} != {b!r}")
        else:
            d = abs(fa - fb)
            if math.isfinite(d):
                stats["max_abs_diff"] = max(stats["max_abs_diff"], d)
            if not (d < ABS_TOL or d <= REL_TOL * max(abs(fa), abs(fb))) and fa != fb:
                out.append(f"{path}: {a!r} != {b!r} (diff {d:.3g})")
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing in {'recomputed' if k not in a else 'stored'}")
            else:
                compare(a[k], b[k], f"{path}/{k}", out, stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]", out, stats)
    else:
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    return out, stats


def verdict(a, b, label):
    mism, st = compare(rt(a), rt(b))
    return {"what": label, "agree": not mism, "n_numbers": st["n_numbers"],
            "max_abs_diff": st["max_abs_diff"], "mismatches": mism[:25],
            "n_mismatches": len(mism)}


_CACHE = {}


def load_inputs():
    if _CACHE:
        return _CACHE
    cfg_fi = P.load_config(CFG_FI)
    rows_fi, pub = P.load_log(cfg_fi["logging"]["out"], cfg_fi["portfolio"]["publication_map"])
    cfg_f = P.load_config(CFG_F)
    rows_f, pub_f = P.load_log(cfg_f["logging"]["out"], cfg_f["portfolio"]["publication_map"])
    assert pub == pub_f
    fails = sorted({str(t) for t in jload("results/e1_manifest.json")["goldcheck"]["reference_fails"]},
                   key=int)
    _CACHE.update(cfg_fi=cfg_fi, rows_fi=rows_fi, cfg_f=cfg_f, rows_f=rows_f, pub=pub, fails=fails,
                  rows_fi89=[r for r in rows_fi if str(r["task"]) not in set(fails)],
                  rows_f89=[r for r in rows_f if str(r["task"]) not in set(fails)])
    return _CACHE


def scratch_cfg(cfg, name, files):
    """Deep-copied cfg whose results_dir is a scratch dir under results_v2/T17."""
    d = os.path.join(SCRATCH, name)
    os.makedirs(d, exist_ok=True)
    for src in files:
        shutil.copy(src, d)
    c = copy.deepcopy(cfg)
    c["outputs"]["results_dir"] = d
    return c


# ------------------------------------------------- M8: E4 on all defined pairs
def all_pair_arrays(rows, vs, K):
    """Every logged pair: (P,K) correctness, per-check (P,K) accept bits and a
    per-check mask of pairs on which that check is defined on all K attempts.
    Undefined bits are stored as False ONLY as placeholders; masked pairs never
    enter that check's cells (no imputation)."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["agent"], r["task"])][r["attempt"]] = r
    pairs = sorted(by)
    for k in pairs:
        if len(by[k]) < K:
            raise SystemExit(f"pair {k} has fewer than {K} attempts")
    corr = np.array([[bool(by[k][j]["correct"]) for j in sorted(by[k])[:K]] for k in pairs])
    acc, mask = {}, {}
    for v in vs:
        bits = [[by[k][j]["verifiers"].get(v) for j in sorted(by[k])[:K]] for k in pairs]
        mask[v] = np.array([all(b is not None for b in row) for row in bits])
        acc[v] = np.array([[bool(b) if b is not None else False for b in row] for row in bits])
    return pairs, corr, acc, mask


def e4_cells_masked(correct, acc, mask, S, cap, key, idx=None):
    """M.e4_cells(estimator='perpair', split='same'), except that strata are cut
    ONCE on all pairs in `idx` (by the stratifier key, stable sort, exactly as
    e4_cells) and each check's cell then keeps only the pairs on which that
    check is defined. With every mask True this is e4_cells line for line."""
    P_ = correct.shape[0]
    idx = np.arange(P_) if idx is None else np.asarray(idx)
    order = idx[np.argsort(np.asarray(key, float)[idx], kind="stable")]
    strata = np.array_split(order, S)
    pred, meas, names = [], [], []
    n = correct.shape[1]
    for cname, a_full in acc.items():
        for si, st0 in enumerate(strata):
            st = st0[mask[cname][st0]]
            if len(st) < 2:
                continue
            a, c = a_full[st], correct[st]
            real = M._replay_many(a, cap).mean()
            ref = M._replay_many(a & c, cap).mean()
            if ref <= 0:
                continue
            eq = M.expected_attempts_unbiased(a.sum(1), n, cap).sum()
            er = M.expected_attempts_unbiased((a & c).sum(1), n, cap).sum()
            w_pred = float(1.0 - eq / er)
            if not np.isfinite(w_pred):
                continue
            pred.append(w_pred)
            meas.append(1.0 - real / ref)
            names.append(f"{cname}|s{si}")
    return {"predicted": np.array(pred), "measured": np.array(meas), "cells": names}


def e4_null_masked(correct, acc, mask, S, cap, key, n_sim, seed):
    """M.e4_null_permutation with the masked cells: shuffle each pair's attempt
    order jointly across correctness and every check (same rng draws)."""
    rng = np.random.default_rng(seed)
    P_, N = correct.shape
    diffs, slopes, per = [], [], {v: [] for v in acc}
    for _ in range(n_sim):
        perm = np.argsort(rng.random((P_, N)), axis=1)
        rows_ = np.arange(P_)[:, None]
        c = correct[rows_, perm]
        chk = {v: acc[v][rows_, perm] for v in acc}
        cells = e4_cells_masked(c, chk, mask, S, cap, key)
        e = M.e4_endpoints(cells)
        if "paired_diff" in e:
            diffs.append(e["paired_diff"]); slopes.append(e["ols_slope"])
        d = cells["measured"] - cells["predicted"]
        for v in acc:
            sel = [i for i, nm in enumerate(cells["cells"]) if nm.startswith(v + "|")]
            per[v].append(float(np.mean(d[sel])) if sel else float("nan"))
    d, sl = np.array(diffs), np.array(slopes)
    return {"paired_diff_null_mean": float(d.mean()), "paired_diff_null_sd": float(d.std()),
            "paired_diff_null_ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "ols_slope_null_ci": [float(np.quantile(sl, .025)), float(np.quantile(sl, .975))],
            "mde_paired_diff_80pct": float(2.8 * d.std()), "n_sim": len(d),
            "per_check_null_ci": {v: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]
                                  for v, x in per.items()}}


def e4_masked_full(pairs, corr, acc, mask, key, pub, S, K, nc, bs, n_boot):
    cells = e4_cells_masked(corr, acc, mask, S, K, key)
    obs = M.e4_endpoints(cells)
    d = cells["measured"] - cells["predicted"]
    per_obs = {v: float(np.mean([x for x, nm in zip(d, cells["cells"]) if nm.startswith(v + "|")]))
               for v in acc}
    null = e4_null_masked(corr, acc, mask, S, K, key, nc["simulations"], nc["seed"])

    def stat(idx):
        return M.e4_endpoints(e4_cells_masked(corr, acc, mask, S, K, key, idx)).get(
            "paired_diff", float("nan"))

    t = time.time()
    bm, blo, bhi = P.cluster_bootstrap(pairs, pub, stat, n_boot, bs["seed"])
    lo, hi = null["paired_diff_null_ci"]
    return {"n_pairs": len(pairs),
            "n_pairs_per_check": {v: int(mask[v].sum()) for v in acc},
            "n_cells": obs["n_cells"], "cells": cells["cells"],
            "paired_diff": obs["paired_diff"], "paired_diff_ci": [blo, bhi],
            "bootstrap_resamples": n_boot, "bootstrap_seconds": round(time.time() - t, 1),
            "null_ci": [lo, hi], "consistent_with_null": bool(lo <= obs["paired_diff"] <= hi),
            "ols_slope": obs["ols_slope"], "ols_slope_null_ci": null["ols_slope_null_ci"],
            "mde_paired_diff_80pct": null["mde_paired_diff_80pct"],
            "null_mean": null["paired_diff_null_mean"],
            "per_check": {v: {"paired_diff": per_obs[v], "null_ci": null["per_check_null_ci"][v],
                              "n_pairs": int(mask[v].sum())} for v in acc}}


def part_m8_e4():
    I = load_inputs()
    cfg, rows, pub = I["cfg_fi"], I["rows_fi"], I["pub"]
    an = cfg["analysis"]
    K, S, nc, bs = an["persistence_limit"], an["strata"], an["null_calibration"], an["bootstrap"]
    out = {}
    pairs, corr, acc, mask = all_pair_arrays(rows, ENABLED, K)
    key = P.stratifier(cfg, rows, pairs, K)
    common = np.all([mask[v] for v in ENABLED], axis=0)
    i404 = np.where(common)[0]
    pairs404 = [pairs[i] for i in i404]
    key404 = P.stratifier(cfg, rows, pairs404, K)
    assert np.array_equal(key404, key[i404])
    c404 = corr[i404]; a404 = {v: acc[v][i404] for v in ENABLED}
    m404 = {v: np.ones(len(i404), bool) for v in ENABLED}
    # building-block validation: masked cells == production e4_cells on the intersection
    prod_cells = M.e4_cells(c404, a404, S, K, key404, "perpair", "same")
    mine_cells = e4_cells_masked(c404, a404, m404, S, K, key404)
    out["check_cells_identical_404"] = bool(
        prod_cells["cells"] == mine_cells["cells"]
        and np.array_equal(prod_cells["predicted"], mine_cells["predicted"])
        and np.array_equal(prod_cells["measured"], mine_cells["measured"]))
    prod_null = M.e4_null_permutation(c404, a404, S, K, key404, n_sim=nc["simulations"],
                                      seed=nc["seed"], estimator="perpair", split="same")
    out["prod_null_404"] = prod_null
    out["e404"] = e4_masked_full(pairs404, c404, a404, m404, key404, pub, S, K, nc, bs,
                                 bs["resamples"])
    out["e408"] = e4_masked_full(pairs, corr, acc, mask, key, pub, S, K, nc, bs, bs["resamples"])
    # how the strata move when the 4 pairs come back
    order = np.argsort(key, kind="stable"); strata = np.array_split(order, S)
    where = {}
    for si, st in enumerate(strata):
        for i in st:
            if not common[i]:
                where[f"{pairs[i][0]}|{pairs[i][1]}"] = {"stratum": si, "loao_key": float(key[i])}
    out["e408"]["dropped_pairs_strata"] = where
    out["e408"]["stratum_sizes"] = [len(s) for s in strata]
    out["e404"]["stratum_sizes"] = [len(s) for s in np.array_split(np.argsort(key404, kind="stable"), S)]
    # 89-task portfolio: intersection (validation vs robust89 + a pooled CI) and all pairs
    fails = set(I["fails"])
    keep = np.array([pairs[i][1] not in fails for i in range(len(pairs))])
    rows89 = I["rows_fi89"]
    i89 = np.where(keep)[0]; p89 = [pairs[i] for i in i89]
    key89 = P.stratifier(cfg, rows89, p89, K)
    a89 = {v: acc[v][i89] for v in ENABLED}; m89 = {v: mask[v][i89] for v in ENABLED}
    out["e89_all_pairs"] = e4_masked_full(p89, corr[i89], a89, m89, key89, pub, S, K, nc, bs,
                                          bs["resamples"])
    j = np.where(keep & common)[0]; p89i = [pairs[i] for i in j]
    key89i = P.stratifier(cfg, rows89, p89i, K)
    out["e89_intersection"] = e4_masked_full(
        p89i, corr[j], {v: acc[v][j] for v in ENABLED}, {v: np.ones(len(j), bool) for v in ENABLED},
        key89i, pub, S, K, nc, bs, bs["resamples"])
    return out


# ------------------------------------------------------ M8: undefined records
def part_m8_undefined():
    I = load_inputs()
    rows = I["rows_fi"]
    e4 = jload("results_e11FI/e4.json")
    rej = [json.loads(l) for l in open(I["cfg_fi"]["analysis"]["e11"]["out"])]
    by_key = defaultdict(list)
    for d in rej:
        by_key[d["key"]].append(d)
    undefined_calls = [{k: v for k, v in d.items() if k != "render_sha256"}
                       for d in rej if d["accept"] is None]
    items = []
    for r in rows:
        for v in ENABLED:
            if r["verifiers"].get(v) is None:
                role = {V4: "v4", V5: "v5"}.get(v)
                model = r["judge_models"][role] if role else None
                key = f"{r['agent']}|{r['task']}|{r['attempt']}"
                recs = [d for d in by_key[key] if d["model"] == model]
                items.append({
                    "pair": f"{r['agent']}|{r['task']}", "attempt": r["attempt"], "check": v,
                    "judge_role": role, "judge_model": model,
                    "family_relation": "same-family (v4)" if role == "v4" else "cross-family (v5)",
                    "figure_task": r["figure_task"], "correct": r["correct"],
                    "other_bits_same_attempt": {u: r["verifiers"][u] for u in ENABLED},
                    "rejudge_records_for_this_model": [
                        {x: d.get(x) for x in ("cond", "score", "accept", "undefined_reason", "tokens",
                                               "prompt_tokens", "n_images", "provider", "at")}
                        for d in recs]})
    # pairs defined per check and what e4.json's 'dropped_per_verifier' actually counts
    pairs, _, _, mask = all_pair_arrays(rows, ENABLED, 10)
    common = np.all([mask[v] for v in ENABLED], axis=0)
    dropped = sorted(f"{pairs[i][0]}|{pairs[i][1]}" for i in np.where(~common)[0])
    return {"undefined_attempts_in_FI_log": items,
            "undefined_calls_in_e11_rejudge": undefined_calls,
            "pairs_defined_per_check": {v: int(mask[v].sum()) for v in ENABLED},
            "pairs_intersection": int(common.sum()), "dropped_pairs": dropped,
            "stored_e4_pair_set": e4["pair_set"]}


# ------------------------------------------------------------- stage runner
STAGE_SPECS = {
    # tag: (stage function name, condition, needs scratch results_dir files)
    "e2": ("stage_e2", "FI"), "e3": ("stage_e3", "FI"), "e4": ("stage_e4", "FI"),
    "e4b": ("stage_e4b", "FI"), "e4c": ("stage_e4c", "FI"), "e5": ("stage_e5", "FI"),
    "e7": ("stage_e7", "FI"), "e8": ("stage_e8", "FI"), "e6FI": ("stage_e6", "FI"),
    "e6F": ("stage_e6", "F"), "e6nfF": ("stage_e6nf", "F"),
}
STORED = {"e2": "results_e11FI/e2.json", "e3": "results_e11FI/e3.json",
          "e4": "results_e11FI/e4.json", "e4b": "results_e11FI/e4b.json",
          "e4c": "results_e11FI/e4c.json", "e5": "results_e11FI/e5.json",
          "e7": "results_e11FI/e7.json", "e8": "results_e11FI/e8.json",
          "e6FI": "results_e11FI/e6.json", "e6F": "results_e11F/e6.json",
          "e6nfF": "results_e11F/e6nf.json"}


def run_stage(tag, subset):
    I = load_inputs()
    fn, cond = STAGE_SPECS[tag]
    cfg = copy.deepcopy(I["cfg_fi"] if cond == "FI" else I["cfg_f"])
    cfg["outputs"]["results_dir"] = os.path.join(SCRATCH, "unused_" + cond)  # never written
    if subset == "full":
        rows = I["rows_fi"] if cond == "FI" else I["rows_f"]
    else:
        rows = I["rows_fi89"] if cond == "FI" else I["rows_f89"]
    res = getattr(P, fn)(cfg, rows, I["pub"])
    return {"stage": fn, "cond": cond, "subset": subset, "n_attempts": len(rows),
            "n_tasks": len({r["task"] for r in rows}), "result": rt(res)}


# ------------------------------------------- scaffold contrast within judge
def scaffold_within_judge(cfg, rows, pub):
    """P.stage_e11's nested scaffold() on a derived log: judge model m's verdict
    on an attempt is the v4 bit if judge_models.v4 == m, else the v5 bit. The
    per-task sum is computed from counts (identical terms; only the summation
    order over tasks differs from the original set iteration)."""
    bs = cfg["analysis"]["bootstrap"]
    fam = cfg["analysis"]["e11"]["judges"]
    nb = bs["resamples"] // 5
    kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
    R = {kf(r): r for r in rows}
    keys = sorted(R)
    verdict_of = {}
    for m in fam:
        d = {}
        for k in keys:
            r = R[k]
            if r["judge_models"]["v4"] == m:
                d[k] = r["verifiers"].get(V4)
            else:
                assert r["judge_models"]["v5"] == m
                d[k] = r["verifiers"].get(V5)
        verdict_of[m] = d
    items = lambda ks: [(k.split("|")[0], k.split("|")[1]) for k in ks]
    pairs_ = {"DeepSeek": ("a1", "a2"), "Anthropic": ("a3", "a4")}

    def scaffold(acc, direct, debug, side):
        ks = [k for k in keys if R[k]["agent"] in (direct, debug) and acc.get(k) is not None
              and R[k]["correct"] == side]
        tasks = sorted({R[k]["task"] for k in ks})
        tix = {t: i for i, t in enumerate(tasks)}
        ti = np.array([tix[R[k]["task"]] for k in ks], int)
        is_dbg = np.array([R[k]["agent"] == debug for k in ks])
        bit = np.array([bool(acc[k]) for k in ks], float)
        T = len(tasks)

        def D(i):
            i = np.asarray(i, int)
            t_, g_, b_ = ti[i], is_dbg[i], bit[i]
            na = np.bincount(t_[g_], minlength=T).astype(float)
            sa = np.bincount(t_[g_], weights=b_[g_], minlength=T)
            nb_ = np.bincount(t_[~g_], minlength=T).astype(float)
            sb = np.bincount(t_[~g_], weights=b_[~g_], minlength=T)
            ok = (na > 0) & (nb_ > 0)
            if not ok.any():
                return float("nan")
            w = np.minimum(na[ok], nb_[ok])
            num = float(np.sum(w * (sa[ok] / na[ok] - sb[ok] / nb_[ok])))
            den = float(np.sum(w))
            return num / den if den else float("nan")

        est = D(np.arange(len(ks)))
        _, lo, hi, p = P.cluster_bootstrap_p(items(ks), pub, D, nb, bs["seed"])
        return {"n": len(ks), "self_debug_minus_direct": float(est), "ci": [lo, hi], "p": p}

    return {m.split("/")[1]: {fam_: {"wrong_alpha": scaffold(verdict_of[m], d_, s_, False),
                                     "correct_eta": scaffold(verdict_of[m], d_, s_, True)}
                              for fam_, (d_, s_) in pairs_.items()}
            for m in fam}


def part_scaffold(subset):
    I = load_inputs()
    rows = I["rows_fi"] if subset == "full" else I["rows_fi89"]
    return {"subset": subset, "n_attempts": len(rows),
            "result": rt(scaffold_within_judge(I["cfg_fi"], rows, I["pub"]))}


# ----------------------------------------------------------------------- E9
def part_m5_e9():
    I = load_inputs()
    cfg = scratch_cfg(I["cfg_fi"], "rd_e9_full", ["results_e11FI/e9_judge_views.json"])
    res = rt(P.stage_e9(cfg, I["rows_fi"], I["pub"]))
    stored = jload("results_e11FI/e9.json")
    e1_e9 = jload("results/e9.json")
    f_e9 = jload("results_e11F/e9.json")
    review = jload("results/e9_review_e11.json")
    aw_key = lambda x: f"{x['agent']}|{x['task']}|{x['attempt']}"
    ab_key = lambda x: (x["task"], f"{x['example']['agent']}|{x['task']}|{x['example']['attempt']}")
    sel = {"FI_recomputed": res, "FI_stored": stored, "F_stored": f_e9, "E1_logging_pass": e1_e9}
    rev_aw = [x["attempt_key"] for x in review["accepted_wrong"]]
    rev_ab = [(x["task"], x["example_attempt"]) for x in review["abandoned_first"]]
    comp = {}
    for name, s in sel.items():
        aw = [aw_key(x) for x in s["accepted_wrong"]]
        ab = [ab_key(x) for x in s["abandoned_first"]]
        comp[name] = {
            "accepted_wrong_same_order": aw == rev_aw,
            "accepted_wrong_key_matches": len(set(aw) & set(rev_aw)),
            "accepted_wrong_task_matches": len({k.split("|")[1] for k in aw} & {k.split("|")[1] for k in rev_aw}),
            "abandoned_tasks_same_order": [t for t, _ in ab] == [t for t, _ in rev_ab],
            "abandoned_task_matches": len({t for t, _ in ab} & {t for t, _ in rev_ab}),
            "abandoned_example_key_matches": len({e for _, e in ab} & {e for _, e in rev_ab}),
        }
    # accepted_by agreement with the FI selection
    fi_by = {aw_key(x): x["accepted_by"] for x in res["accepted_wrong"]}
    acc_by_mism = [x["attempt_key"] for x in review["accepted_wrong"]
                   if [a for a in fi_by.get(x["attempt_key"], []) if a in ("v4", "v5")] != sorted(x["accepted_by"])]
    # mean-rank ties at the cut (bottom-20 boundary) in the recomputed selection
    ab_ranks = [x["mean_index_rank"] for x in res["abandoned_first"]]
    return {"recomputed_vs_stored_FI": verdict(res, stored, "stage_e9 on FI rows vs results_e11FI/e9.json"),
            "accepted_wrong_identical": res["accepted_wrong"] == stored["accepted_wrong"],
            "abandoned_first_identical": res["abandoned_first"] == stored["abandoned_first"],
            "review_vs_selections": comp,
            "review_accepted_by_mismatch_vs_FI": acc_by_mism,
            "review_figure_tasks_claimed": review["summary"]["accepted_wrong"].get("figure_tasks"),
            "fi_selection_figure_tasks": sum(bool(x["figure_task"]) for x in res["accepted_wrong"]),
            "fi_selection_per_agent": {a: sum(x["agent"] == a for x in res["accepted_wrong"])
                                       for a in ("a1", "a2", "a3", "a4")},
            "fi_selection_per_judge_agent": {j: {a: sum(x["agent"] == a and x["judge"] == j
                                                        for x in res["accepted_wrong"])
                                                 for a in ("a1", "a2", "a3", "a4")} for j in ("v4", "v5")},
            "abandoned_mean_ranks": ab_ranks,
            "lists": {name: {"accepted_wrong": [(x["judge"], aw_key(x)) for x in s["accepted_wrong"]],
                             "abandoned_first": [list(ab_key(x)) for x in s["abandoned_first"]]}
                      for name, s in sel.items() if name != "FI_stored"},
            "review_lists": {"accepted_wrong": rev_aw, "abandoned_first": [list(x) for x in rev_ab]},
            "n_reference_fail_tasks_in_FI_abandoned": sum(x["task"] in set(I["fails"]) for x in res["abandoned_first"]),
            "n_reference_fail_tasks_in_FI_accepted_wrong": sum(x["task"] in set(I["fails"]) for x in res["accepted_wrong"])}


def e9_boundary():
    """Mean INDEX(r_hat) rank of every task (to report ties at the bottom-20 cut)."""
    I = load_inputs()
    cfg, rows, pub = I["cfg_fi"], I["rows_fi"], I["pub"]
    K = cfg["analysis"]["persistence_limit"]; e9 = cfg["analysis"]["e9"]
    agents, tasks, _ = P._e3_pairs(rows)
    _, _, C, A = P._e3_team_arrays(rows, e9["abandon_check"], K)
    rate = P._e3_crossfit_rates(C, A, agents, tasks, pub)
    tie = np.random.default_rng([e9["seed"], 1]).random(len(tasks))
    rank = defaultdict(list); tied_rhat_q = {}
    for a in agents:
        q, r_hat, _ = P._e3_index_scores(a, tasks, C, A, rate, pub, agents)
        order = np.lexsort((tie, -q, -r_hat))
        pos = np.empty(len(tasks), int); pos[order] = np.arange(len(tasks))
        for i, t in enumerate(tasks):
            rank[t].append(int(pos[i]))
        # how many tasks share (r_hat, q) with another task (broken by the seeded draw)
        combo = defaultdict(int)
        for i in range(len(tasks)):
            combo[(float(r_hat[i]), float(q[i]))] += 1
        tied_rhat_q[a] = int(sum(c for c in combo.values() if c > 1))
    mean_rank = {t: float(np.mean(rank[t])) for t in tasks}
    srt = sorted(tasks, key=lambda t: -mean_rank[t])
    return {"rank_21st": mean_rank[srt[20]], "rank_20th": mean_rank[srt[19]],
            "tie_at_cut": mean_rank[srt[19]] == mean_rank[srt[20]],
            "tasks_tied_on_rhat_and_q_per_team": tied_rhat_q}


# --------------------------------------------------------------------- Holm
def part_holm():
    I = load_inputs()
    cfg = I["cfg_fi"]
    out = {}
    # validation: production stage_holm on copies of the stored FI inputs
    files = [f"results_e11FI/{k}.json" for k in ("e4b", "e4c", "e3", "e6", "e8")]
    c_full = scratch_cfg(cfg, "rd_holm_full", files)
    full = rt(P.stage_holm(c_full, I["rows_fi"], I["pub"]))
    out["validation_full"] = verdict(full, jload("results_e11FI/holm.json"),
                                     "stage_holm on copies of results_e11FI inputs vs holm.json")
    out["full"] = full
    # 89 tasks, FI E6 (the production definition: E6 read from the FI results dir)
    for name, e6tag in (("89_e6FI", "e6FI"), ("89_e6F", "e6F")):
        d = os.path.join(SCRATCH, "rd_holm_" + name)
        os.makedirs(d, exist_ok=True)
        for k, tag in (("e4b", "e4b"), ("e4c", "e4c"), ("e3", "e3"), ("e6", e6tag), ("e8", "e8")):
            jsave(os.path.join(d, f"{k}.json"), load_part(f"s89_{tag}")["result"])
        c = copy.deepcopy(cfg); c["outputs"]["results_dir"] = d
        out[name] = rt(P.stage_holm(c, I["rows_fi89"], I["pub"]))
    # full data with E6 taken from the F log (the paper's E6), for the same comparison
    d = os.path.join(SCRATCH, "rd_holm_full_e6F")
    os.makedirs(d, exist_ok=True)
    for k in ("e4b", "e4c", "e3", "e8"):
        shutil.copy(f"results_e11FI/{k}.json", d)
    shutil.copy("results_e11F/e6.json", d)
    c = copy.deepcopy(cfg); c["outputs"]["results_dir"] = d
    out["full_e6F"] = rt(P.stage_holm(c, I["rows_fi"], I["pub"]))
    # the same numbers straight through M.holm, as a cross-check of the wiring
    r = load_part("s89_e3")["result"]; B = str(r["primary_budget_per_task"])
    raw = {"E4b": load_part("s89_e4b")["result"][V4]["slope_measured_p"],
           "E4c": load_part("s89_e4c")["result"][V4]["yield_rate_p"],
           "E3": r[V4][B]["INDEX_r"]["delta_yield_p"],
           "E6": load_part("s89_e6FI")["result"]["same_minus_cross"]["corr_p"],
           "E8": load_part("s89_e8")["result"][V4]["diff_yield_p"]}
    out["m_holm_crosscheck_89_v4"] = {"raw": raw, "adj": M.holm(raw),
                                      "matches_stage_holm": all(
                                          abs(M.holm(raw)[k] - out["89_e6FI"][V4][k]["p_holm"]) < 1e-12
                                          for k in raw)}
    return out


# ------------------------------------------------------------ part registry
PARTS = {"m8_undefined": part_m8_undefined, "m8_e4": part_m8_e4, "m5_e9": part_m5_e9,
         "m5_e9_boundary": e9_boundary,
         "scaffold_full": lambda: part_scaffold("full"),
         "scaffold_89": lambda: part_scaffold("89")}
for _t in STAGE_SPECS:
    PARTS[f"s89_{_t}"] = (lambda t: (lambda: run_stage(t, "89")))(_t)
    PARTS[f"full_{_t}"] = (lambda t: (lambda: run_stage(t, "full")))(_t)
PARTS["holm"] = part_holm  # needs the s89_* parts
ORDER_HEAVY_FIRST = (["s89_e4b", "full_e4b", "s89_e5", "full_e5", "s89_e3", "full_e3",
                      "s89_e2", "full_e2", "s89_e6F", "full_e6F", "s89_e6FI", "full_e6FI",
                      "s89_e8", "full_e8", "s89_e4", "full_e4", "scaffold_full", "scaffold_89",
                      "m8_e4", "s89_e4c", "full_e4c", "s89_e6nfF", "full_e6nfF", "s89_e7",
                      "full_e7", "m5_e9", "m5_e9_boundary", "m8_undefined"])
assert set(ORDER_HEAVY_FIRST) | {"holm"} == set(PARTS), set(PARTS) ^ set(ORDER_HEAVY_FIRST)


def part_path(name):
    return os.path.join(PARTS_DIR, f"{name}.json")


def load_part(name):
    return jload(part_path(name))["data"]


def run_part(name, force=False):
    path = part_path(name)
    if os.path.exists(path) and not force:
        print(f"[{name}] cached", flush=True)
        return
    t = time.time()
    print(f"[{name}] running", flush=True)
    data = PARTS[name]()
    jsave(path, {"part": name, "seconds": round(time.time() - t, 1),
                 "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "data": data})
    print(f"[{name}] done in {time.time() - t:.1f}s", flush=True)


def run_parallel(names, jobs, force):
    todo = [n for n in names if force or not os.path.exists(part_path(n))]
    running = []
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    while todo or running:
        while todo and len(running) < jobs:
            n = todo.pop(0)
            log = open(os.path.join(OUT, "logs", f"{n}.log"), "w")
            cmd = [sys.executable, os.path.abspath(__file__), "--part", n] + (["--force"] if force else [])
            running.append((n, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
            print(f"started {n}", flush=True)
        time.sleep(2)
        for item in list(running):
            n, p, log = item
            if p.poll() is not None:
                log.close(); running.remove(item)
                print(f"finished {n} (exit {p.returncode})", flush=True)
                if p.returncode != 0:
                    raise SystemExit(f"part {n} failed; see {OUT}/logs/{n}.log")


# ================================================================= assemble
def f3(x):
    return None if x is None else round(float(x), 3)


def ci3(c):
    return None if c is None else [round(float(c[0]), 3), round(float(c[1]), 3)]


def excl0(c):
    return not (c[0] <= 0 <= c[1])


def assemble():
    I = load_inputs()
    t0 = time.time()
    res = {"task": "T17 (REDFLAGS M8, m5, ledger P3-e): exclusions and label noise",
           "command": "python3 code/assay_v2_T17.py",
           "inputs": {"primary_log": I["cfg_fi"]["logging"]["out"],
                      "family_log": I["cfg_f"]["logging"]["out"],
                      "rejudge": I["cfg_fi"]["analysis"]["e11"]["out"],
                      "reference_fails": I["fails"],
                      "bootstrap": I["cfg_fi"]["analysis"]["bootstrap"],
                      "null_calibration": I["cfg_fi"]["analysis"]["null_calibration"]},
           "part_seconds": {n: jload(part_path(n))["seconds"] for n in PARTS if os.path.exists(part_path(n))}}
    val = {}

    # ---------------- validation: full-data stages vs stored outputs
    for tag, path in STORED.items():
        val[f"full_{tag}_vs_{path}"] = verdict(load_part(f"full_{tag}")["result"], jload(path),
                                               f"P.stage_{tag} on all 102 tasks vs {path}")
    # E4 building blocks on the 404-pair intersection
    m8 = load_part("m8_e4")
    e4s, e4t = jload("results_e11FI/e4.json"), jload("results_e11FI/e4table.json")
    val["m8_cells_identical_to_M.e4_cells_404"] = {"agree": m8["check_cells_identical_404"]}
    val["m8_masked_e4_404_vs_e4.json_e4table.json"] = verdict(
        {"paired_diff": m8["e404"]["paired_diff"], "ols_slope": m8["e404"]["ols_slope"],
         "null_ci": m8["e404"]["null_ci"], "mde": m8["e404"]["mde_paired_diff_80pct"],
         "paired_diff_ci": m8["e404"]["paired_diff_ci"],
         "ols_slope_null_ci": m8["e404"]["ols_slope_null_ci"],
         "prod_null_ci": m8["prod_null_404"]["paired_diff_null_ci"],
         "per_check": {v: m8["e404"]["per_check"][v]["paired_diff"] for v in ENABLED},
         "per_check_null": {v: m8["e404"]["per_check"][v]["null_ci"] for v in ENABLED}},
        {"paired_diff": e4s["observed"]["paired_diff"], "ols_slope": e4s["observed"]["ols_slope"],
         "null_ci": e4s["null"]["paired_diff_null_ci"], "mde": e4s["null"]["mde_paired_diff_80pct"],
         "paired_diff_ci": e4t["pooled"]["paired_diff_ci"],
         "ols_slope_null_ci": e4t["pooled"]["ols_slope_null_ci"],
         "prod_null_ci": e4s["null"]["paired_diff_null_ci"],
         "per_check": {v: e4t["per_check"][v]["paired_diff"] for v in ENABLED},
         "per_check_null": {v: e4t["per_check"][v]["null_ci"] for v in ENABLED}},
        "masked all-pairs E4 code with every mask True (404 pairs) vs e4.json + e4table.json")
    # 89 tasks vs robust89.json (production stage functions on filtered rows)
    r89 = jload("results_e11FI/robust89.json")
    s = {t: load_part(f"s89_{t}")["result"] for t in STAGE_SPECS}
    e4_89 = s["e4"]
    mine89 = {"paired_diff": e4_89["observed"]["paired_diff"], "null_ci": e4_89["null"]["paired_diff_null_ci"],
              "consistent": e4_89["consistent_with_null"], "split": e4_89["split"],
              "verdict_stable_across_agents": e4_89["verdict_stable_across_agents"],
              "other_split": {"split": e4_89["other_split"]["split"],
                              "paired_diff": e4_89["other_split"]["observed"]["paired_diff"],
                              "null_ci": e4_89["other_split"]["null_ci"],
                              "consistent": e4_89["other_split"]["consistent_with_null"]}}
    val["s89_e4_vs_robust89.e4"] = verdict(mine89, r89["e4"], "P.stage_e4 on 89-task FI rows vs robust89.json e4")
    val["m8_masked_e4_89_intersection_vs_robust89.e4"] = verdict(
        {"paired_diff": m8["e89_intersection"]["paired_diff"], "null_ci": m8["e89_intersection"]["null_ci"]},
        {"paired_diff": r89["e4"]["paired_diff"], "null_ci": r89["e4"]["null_ci"]},
        "masked E4 code on the 89-task intersection vs robust89.json e4")
    e4b89 = {v: {"slope_measured": s["e4b"][v]["slope_measured"],
                 "slope_measured_ci": s["e4b"][v]["slope_measured_ci"],
                 "slope_ship_err_ci": s["e4b"][v]["slope_ship_err_ci"],
                 "regressive": s["e4b"][v]["regressive_measured"]} for v in ENABLED}
    val["s89_e4b_vs_robust89.e4b"] = verdict(e4b89, r89["e4b"], "89-task e4b vs robust89")
    val["s89_e4c_vs_robust89.e4c"] = verdict(
        {v: {"flat": s["e4c"][v]["flat"], "yield_consistent": s["e4c"][v]["yield_consistent"]} for v in ENABLED},
        r89["e4c"], "89-task e4c vs robust89")
    e6x = s["e6FI"]
    val["s89_e6FI_vs_robust89.e6"] = verdict(
        {"same": [e6x[V4]["corr_alpha_vs_hardness"], e6x[V4]["corr_ci"]],
         "cross": [e6x[V5]["corr_alpha_vs_hardness"], e6x[V5]["corr_ci"]],
         "diff": [e6x["same_minus_cross"]["corr"], e6x["same_minus_cross"]["corr_ci"]]},
        r89["e6"], "89-task e6 (FI log, as robust89) vs robust89")
    val["s89_e8_vs_robust89.e8"] = verdict(
        {v: {"diff_yield": [s["e8"][v]["diff_yield"], s["e8"][v]["diff_yield_ci"]],
             "diff_precision_thresholded": [s["e8"][v]["diff_precision_thresholded"],
                                            s["e8"][v]["diff_precision_thresholded_ci"]]} for v in (V4, V5)},
        r89["e8"], "89-task e8 vs robust89")
    sc_full = load_part("scaffold_full")["result"]
    val["scaffold_full_vs_e11.json_FI"] = verdict(
        sc_full, jload("results/e11.json")["scaffold_within_judge_model"]["FI"],
        "scaffold contrast re-implemented on the FI log vs results/e11.json scaffold_within_judge_model.FI")
    holm = load_part("holm")
    val["holm_full_vs_holm.json"] = holm["validation_full"]
    e9 = load_part("m5_e9")
    val["e9_FI_vs_e9.json"] = e9["recomputed_vs_stored_FI"]
    und = load_part("m8_undefined")
    val["m8_dropped_pairs_match_e4.json"] = {
        "agree": und["dropped_pairs"] == ["|".join(p) for p in und["stored_e4_pair_set"]["dropped_pairs"]]}
    res["validation"] = val
    res["validation_all_agree"] = all(v.get("agree") for v in val.values())

    # ---------------- M8
    e408, e404 = m8["e408"], m8["e404"]
    res["M8"] = {
        "undefined_attempts_in_FI_log": und["undefined_attempts_in_FI_log"],
        "undefined_calls_in_e11_rejudge": und["undefined_calls_in_e11_rejudge"],
        "pairs_defined_per_check": und["pairs_defined_per_check"],
        "note_dropped_per_verifier": ("e4.json pair_set.dropped_per_verifier counts, per check, pairs on "
                                      "which that check IS defined but which are dropped because another "
                                      "check is not; the undefined check is v4 for a4|32 and v5 for a1|61, "
                                      "a2|66, a2|75 (the task brief had these two labels swapped)."),
        "e4_404_intersection": e404, "e4_408_all_pairs": e408,
        "e4_89_all_pairs": m8["e89_all_pairs"], "e4_89_intersection": m8["e89_intersection"],
        "delta_408_minus_404": e408["paired_diff"] - e404["paired_diff"],
    }

    # ---------------- P3-e table
    full = {t: jload(p) for t, p in STORED.items()}
    e11 = jload("results/e11.json")["scaffold_within_judge_model"]["FI"]
    sc89 = load_part("scaffold_89")["result"]
    rows_tab = []

    def add(name, f, e, concl_f=None, concl_e=None, fmt="2"):
        rows_tab.append({"quantity": name, "full_102": f, "tasks_89": e,
                         "conclusion_full": concl_f, "conclusion_89": concl_e,
                         "conclusion_changes": (None if concl_f is None else concl_f != concl_e)})

    for v in ENABLED:
        a, b = full["e2"][v], s["e2"][v]
        add(f"Table1 {v[:2]} eta/alpha/margin [CI]",
            [round(a["eta"], 2), round(a["alpha"], 2), round(a["margin"], 2), [round(x, 2) for x in a["margin_ci"]]],
            [round(b["eta"], 2), round(b["alpha"], 2), round(b["margin"], 2), [round(x, 2) for x in b["margin_ci"]]],
            "margin identified" if a["identified"] else "not identified",
            "margin identified" if b["identified"] else "not identified")
    wa = lambda d: [d[m][f]["wrong_alpha"]["self_debug_minus_direct"] for m in d for f in d[m]]
    wci = lambda d: [d[m][f]["wrong_alpha"]["ci"] for m in d for f in d[m]]
    ce = lambda d: max(abs(d[m][f]["correct_eta"]["self_debug_minus_direct"]) for m in d for f in d[m])
    add("Scaffold (self-debug - direct) wrong-attempt accept, within judge model: range",
        [round(min(wa(e11)), 2), round(max(wa(e11)), 2)], [round(min(wa(sc89)), 2), round(max(wa(sc89)), 2)],
        "all four CIs > 0" if all(c[0] > 0 for c in wci(e11)) else "not all CIs > 0",
        "all four CIs > 0" if all(c[0] > 0 for c in wci(sc89)) else "not all CIs > 0")
    add("Scaffold correct-attempt accept, max |diff|", round(ce(e11), 2), round(ce(sc89), 2),
        "<= 0.03" if ce(e11) <= 0.035 else "> 0.03", "<= 0.03" if ce(sc89) <= 0.035 else "> 0.03")
    e4f = full["e4"]
    e4t_ci = e4t["pooled"]["paired_diff_ci"]
    add("E4 pooled paired diff [95% CI] null [95%] (intersection)",
        [f3(e4f["observed"]["paired_diff"]), ci3(e4t_ci), ci3(e4f["null"]["paired_diff_null_ci"])],
        [f3(e4_89["observed"]["paired_diff"]), ci3(m8["e89_intersection"]["paired_diff_ci"]),
         ci3(e4_89["null"]["paired_diff_null_ci"])],
        "consistent with null" if e4f["consistent_with_null"] else "outside null",
        "consistent with null" if e4_89["consistent_with_null"] else "outside null")
    add("E4 pooled, all defined pairs (M8 variant)",
        [f3(e408["paired_diff"]), ci3(e408["paired_diff_ci"]), ci3(e408["null_ci"])],
        [f3(m8["e89_all_pairs"]["paired_diff"]), ci3(m8["e89_all_pairs"]["paired_diff_ci"]),
         ci3(m8["e89_all_pairs"]["null_ci"])],
        "consistent with null" if e408["consistent_with_null"] else "outside null",
        "consistent with null" if m8["e89_all_pairs"]["consistent_with_null"] else "outside null")
    add("E4 OLS slope", round(e4f["observed"]["ols_slope"], 2), round(e4_89["observed"]["ols_slope"], 2))
    add("E4 leave-one-agent-out verdict stable", e4f["verdict_stable_across_agents"],
        e4_89["verdict_stable_across_agents"], e4f["verdict_stable_across_agents"],
        e4_89["verdict_stable_across_agents"])
    for v in (V4, V5, "v1_executes"):
        a, b = full["e4b"][v], s["e4b"][v]
        add(f"E4b {v[:2]} measured slope [CI] / predicted",
            [round(a["slope_measured"], 2), [round(x, 2) for x in a["slope_measured_ci"]], round(a["slope_predicted"], 2)],
            [round(b["slope_measured"], 2), [round(x, 2) for x in b["slope_measured_ci"]], round(b["slope_predicted"], 2)],
            "regressive" if a["regressive_measured"] else "not regressive",
            "regressive" if b["regressive_measured"] else "not regressive")
    a, b = full["e4b"][V4]["strata"], s["e4b"][V4]["strata"]
    add("E4b v4 measured withdrawal hardest / easiest stratum",
        [round(a[0]["measured"], 2), round(a[-1]["measured"], 2)], [round(b[0]["measured"], 2), round(b[-1]["measured"], 2)])
    add("E4b all five checks regressive", all(full["e4b"][v]["regressive_measured"] for v in ENABLED),
        all(s["e4b"][v]["regressive_measured"] for v in ENABLED),
        all(full["e4b"][v]["regressive_measured"] for v in ENABLED),
        all(s["e4b"][v]["regressive_measured"] for v in ENABLED))
    a, b = full["e4c"][V4], s["e4c"][V4]
    add("E4c v4 yield rate, permutation CI, p",
        [f3(a["yield_rate"]), ci3(a["yield_rate_null_ci"]), round(a["yield_rate_p"], 2)],
        [f3(b["yield_rate"]), ci3(b["yield_rate_null_ci"]), round(b["yield_rate_p"], 2)],
        "consistent" if a["yield_consistent"] else "inconsistent",
        "consistent" if b["yield_consistent"] else "inconsistent")
    add("E4c v4 ratio vs order-free per stratum; slope [null CI]",
        [[round(x["ratio_vs_orderfree"], 2) for x in a["strata"]], round(a["slope"], 2), [round(x, 2) for x in a["slope_null_ci"]]],
        [[round(x["ratio_vs_orderfree"], 2) for x in b["strata"]], round(b["slope"], 2), [round(x, 2) for x in b["slope_null_ci"]]],
        "flat" if a["flat"] else "not flat", "flat" if b["flat"] else "not flat")
    add("E4c every check yield-consistent and flat",
        all(full["e4c"][v]["yield_consistent"] and full["e4c"][v]["flat"] for v in ENABLED),
        all(s["e4c"][v]["yield_consistent"] and s["e4c"][v]["flat"] for v in ENABLED),
        all(full["e4c"][v]["yield_consistent"] and full["e4c"][v]["flat"] for v in ENABLED),
        all(s["e4c"][v]["yield_consistent"] and s["e4c"][v]["flat"] for v in ENABLED))
    for k in ("3", "5", "10"):
        a, b = full["e5"]["cap_sweep"][k], s["e5"]["cap_sweep"][k]
        add(f"E5 cap sweep K={k}: paired diff, null CI, cap-ignored diff",
            [f3(a["paired_diff"]), ci3(a["null_ci"]), round(a["paired_diff_if_cap_ignored"], 2)],
            [f3(b["paired_diff"]), ci3(b["null_ci"]), round(b["paired_diff_if_cap_ignored"], 2)],
            "consistent" if a["consistent"] else "outside", "consistent" if b["consistent"] else "outside")
    a, b = full["e5"]["negative_control"]["v4"][-1], s["e5"]["negative_control"]["v4"][-1]
    add("E5 negative control v4@90: alpha, measured, predicted",
        [f3(a["alpha"]), f3(a["withdrawal_measured"]), f3(a["withdrawal_predicted"])],
        [f3(b["alpha"]), f3(b["withdrawal_measured"]), f3(b["withdrawal_predicted"])])
    rw = lambda d: [round(min(x["within_task_margin"] for x in d.values()), 2),
                    round(max(x["within_task_margin"] for x in d.values()), 2)]
    add("E5 placebo passes; real within-task margins range",
        [full["e5"]["placebo_passes"], rw(full["e5"]["real_within_task_margin"])],
        [s["e5"]["placebo_passes"], rw(s["e5"]["real_within_task_margin"])],
        full["e5"]["placebo_passes"], s["e5"]["placebo_passes"])
    a, b = full["e6F"], s["e6F"]
    for v, nm in ((V4, "same"), (V5, "cross")):
        add(f"E6 (F log) corr(alpha_t, 1-p_t) {nm} [CI]",
            [round(a[v]["corr_alpha_vs_hardness"], 2), [round(x, 2) for x in a[v]["corr_ci"]]],
            [round(b[v]["corr_alpha_vs_hardness"], 2), [round(x, 2) for x in b[v]["corr_ci"]]],
            "negative, CI<0" if a[v]["corr_ci"][1] < 0 else "CI covers 0",
            "negative, CI<0" if b[v]["corr_ci"][1] < 0 else "CI covers 0")
    add("E6 (F log) same-cross corr diff [CI]",
        [round(a["same_minus_cross"]["corr"], 2), [round(x, 2) for x in a["same_minus_cross"]["corr_ci"]]],
        [round(b["same_minus_cross"]["corr"], 2), [round(x, 2) for x in b["same_minus_cross"]["corr_ci"]]],
        "null" if not excl0(a["same_minus_cross"]["corr_ci"]) else "differs",
        "null" if not excl0(b["same_minus_cross"]["corr_ci"]) else "differs")
    add("E6 (F log) same-cross pooled precision diff [CI]",
        [f3(a["same_minus_cross"]["precision"]), ci3(a["same_minus_cross"]["precision_ci"])],
        [f3(b["same_minus_cross"]["precision"]), ci3(b["same_minus_cross"]["precision_ci"])],
        "null" if not excl0(a["same_minus_cross"]["precision_ci"]) else "differs",
        "null" if not excl0(b["same_minus_cross"]["precision_ci"]) else "differs")
    add("E6 (F log) mean alpha same / cross", [round(a[V4]["mean_alpha"], 2), round(a[V5]["mean_alpha"], 2)],
        [round(b[V4]["mean_alpha"], 2), round(b[V5]["mean_alpha"], 2)])
    a, b = full["e6nfF"], s["e6nfF"]
    add("E6 non-figure (F): corr diff [CI]; precision diff [CI]; tasks",
        [round(a["same_minus_cross"]["corr"], 2), [round(x, 2) for x in a["same_minus_cross"]["corr_ci"]],
         f3(a["same_minus_cross"]["precision"]), ci3(a["same_minus_cross"]["precision_ci"]), a["tasks"]],
        [round(b["same_minus_cross"]["corr"], 2), [round(x, 2) for x in b["same_minus_cross"]["corr_ci"]],
         f3(b["same_minus_cross"]["precision"]), ci3(b["same_minus_cross"]["precision_ci"]), b["tasks"]],
        "null" if not (excl0(a["same_minus_cross"]["corr_ci"]) or excl0(a["same_minus_cross"]["precision_ci"])) else "differs",
        "null" if not (excl0(b["same_minus_cross"]["corr_ci"]) or excl0(b["same_minus_cross"]["precision_ci"])) else "differs")
    add("E7 trend p (correct, accept_v2)",
        [round(full["e7"]["correct"]["p_value"], 2), round(full["e7"]["accept_v2"]["p_value"], 2)],
        [round(s["e7"]["correct"]["p_value"], 2), round(s["e7"]["accept_v2"]["p_value"], 2)],
        "no trend" if min(full["e7"]["correct"]["p_value"], full["e7"]["accept_v2"]["p_value"]) > 0.05 else "trend",
        "no trend" if min(s["e7"]["correct"]["p_value"], s["e7"]["accept_v2"]["p_value"]) > 0.05 else "trend")
    for v in (V4, V5):
        a, b = full["e8"][v], s["e8"][v]
        add(f"E8 {v[:2]} stop-and-ship yield/precision; selection yield",
            [f3(a["stop_and_ship"]["yield"]), f3(a["stop_and_ship"]["precision"]), f3(a["selection_matched"]["yield"])],
            [f3(b["stop_and_ship"]["yield"]), f3(b["stop_and_ship"]["precision"]), f3(b["selection_matched"]["yield"])])
        for dname in ("diff_yield", "diff_precision", "diff_precision_thresholded", "diff_yield_thresholded"):
            add(f"E8 {v[:2]} {dname} [CI]", [f3(a[dname]), ci3(a[dname + "_ci"])], [f3(b[dname]), ci3(b[dname + "_ci"])],
                "CI excludes 0" if excl0(a[dname + "_ci"]) else "CI covers 0",
                "CI excludes 0" if excl0(b[dname + "_ci"]) else "CI covers 0")
    for v in (V4, V5):
        a, b = full["e3"][v]["3"], s["e3"][v]["3"]
        add(f"E3 {v[:2]} B=3 UNIFORM yield (tasks x agents)", [a["UNIFORM"]["yield"], a["UNIFORM"]["tasks"]],
            [b["UNIFORM"]["yield"], b["UNIFORM"]["tasks"]])
        for pol in ("ADAPTIVE", "INDEX_q", "INDEX_r", "ORACLE_r"):
            add(f"E3 {v[:2]} B=3 {pol} delta yield [CI]",
                [a[pol]["delta_yield"], [round(x, 1) for x in a[pol]["delta_yield_ci"]]],
                [b[pol]["delta_yield"], [round(x, 1) for x in b[pol]["delta_yield_ci"]]],
                ("gain" if a[pol]["delta_yield_ci"][0] > 0 else "loss" if a[pol]["delta_yield_ci"][1] < 0 else "null"),
                ("gain" if b[pol]["delta_yield_ci"][0] > 0 else "loss" if b[pol]["delta_yield_ci"][1] < 0 else "null"))
        a, b = full["e3"]["usd_budget"][v]["3"], s["e3"]["usd_budget"][v]["3"]
        add(f"E3 {v[:2]} USD budget: INDEX_r / ADAPTIVE delta [CIs]",
            [a["INDEX_r"]["delta_yield"], a["ADAPTIVE"]["delta_yield"], [round(x, 1) for x in a["INDEX_r"]["delta_yield_ci"]],
             [round(x, 1) for x in a["ADAPTIVE"]["delta_yield_ci"]]],
            [b["INDEX_r"]["delta_yield"], b["ADAPTIVE"]["delta_yield"], [round(x, 1) for x in b["INDEX_r"]["delta_yield_ci"]],
             [round(x, 1) for x in b["ADAPTIVE"]["delta_yield_ci"]]])
    hf = jload("results_e11FI/holm.json")
    for fam_ in (V4, V4 + "|E8_any_difference", V5, V5 + "|E8_any_difference"):
        for k in ("E4b", "E4c", "E3", "E6", "E8"):
            a, b = hf[fam_][k], holm["89_e6FI"][fam_][k]
            add(f"Holm {fam_.replace('_judge_same_family', '').replace('_judge_cross_family', '')} {k}: p, p_holm",
                [round(a["p"], 4), round(a["p_holm"], 4)], [round(b["p"], 4), round(b["p_holm"], 4)],
                "reject" if a["reject_at_05"] else "retain", "reject" if b["reject_at_05"] else "retain")
    # Holm with the paper's E6 (F log) instead of the FI-log E6 production reads
    for fam_ in (V4, V5):
        for k in ("E6",):
            a, b = holm["full_e6F"][fam_][k], holm["89_e6F"][fam_][k]
            add(f"Holm variant E6 from F log, {fam_[:2]} {k}: p, p_holm",
                [round(a["p"], 4), round(a["p_holm"], 4)], [round(b["p"], 4), round(b["p_holm"], 4)],
                "reject" if a["reject_at_05"] else "retain", "reject" if b["reject_at_05"] else "retain")
    res["P3e_table"] = rows_tab
    res["P3e_any_conclusion_changes"] = [r["quantity"] for r in rows_tab if r["conclusion_changes"]]

    # ---- compact headline rows for summary.md (full table stays in result.json)
    def c2(c):
        return f"[{c[0]:.2f}, {c[1]:.2f}]"

    def c3(c):
        return f"[{c[0]:.3f}, {c[1]:.3f}]"

    def chg(prefixes):
        rs = [r for r in rows_tab if any(r["quantity"].startswith(p) for p in prefixes)
              and r["conclusion_changes"] is not None]
        return "**YES**" if any(r["conclusion_changes"] for r in rs) else "no"

    S = []
    for v in (V4, V5):
        S.append((f"Table 1 {v[:2]}: eta, alpha, margin [CI]",
                  *[f"{d[v]['eta']:.2f}, {d[v]['alpha']:.2f}, {d[v]['margin']:.2f} {c2(d[v]['margin_ci'])}"
                    for d in (full["e2"], s["e2"])], chg([f"Table1 {v[:2]}"])))
    S.append(("Table 1 v1 / v2 / v6 margin",
              *[" / ".join(f"{d[v]['margin']:.2f}" for v in ("v1_executes", "v2_schema", "v6_schema_or_cross"))
                + " (alpha " + "/".join(f"{d[v]['alpha']:.2f}" for v in ("v1_executes", "v2_schema", "v6_schema_or_cross")) + ")"
                for d in (full["e2"], s["e2"])], chg(["Table1 v1", "Table1 v2", "Table1 v6"])))
    S.append(("Scaffold, wrong attempts, 4 contrasts (all CIs > 0?)",
              *[f"{min(wa(d)):.2f} to {max(wa(d)):.2f} ({'yes' if all(c[0] > 0 for c in wci(d)) else 'no'}); "
                f"correct max {ce(d):.2f}" for d in (e11, sc89)], chg(["Scaffold"])))
    S.append(("E4 pooled: diff [95% CI], null",
              f"{e4f['observed']['paired_diff']:+.3f} {c3(e4t_ci)}, {c3(e4f['null']['paired_diff_null_ci'])}",
              f"{e4_89['observed']['paired_diff']:+.3f} {c3(m8['e89_intersection']['paired_diff_ci'])}, "
              f"{c3(e4_89['null']['paired_diff_null_ci'])}", chg(["E4 pooled", "E4 leave"])))
    a, b = full["e4b"][V4], s["e4b"][V4]
    S.append(("E4b v4 slope [CI] (pred.); hardest/easiest stratum",
              *[f"{d['slope_measured']:.2f} {c2(d['slope_measured_ci'])} ({d['slope_predicted']:.2f}); "
                f"{d['strata'][0]['measured']:.2f}/{d['strata'][-1]['measured']:.2f}" for d in (a, b)],
              chg(["E4b"])))
    a, b = full["e4c"][V4], s["e4c"][V4]
    S.append(("E4c v4 yield rate [perm. CI], p; all checks consistent+flat",
              *[f"{d['yield_rate']:.3f} {c3(d['yield_rate_null_ci'])}, p={d['yield_rate_p']:.2f}; "
                f"{'yes' if all(x[u]['yield_consistent'] and x[u]['flat'] for u in ENABLED) else 'no'}"
                for d, x in ((a, full["e4c"]), (b, s["e4c"]))], chg(["E4c"])))
    S.append(("E5 cap sweep K=3/5/10 (all in null?); K=inf form off by",
              *[" / ".join(f"{d['cap_sweep'][k]['paired_diff']:+.3f}" for k in ("3", "5", "10"))
                + f" ({'yes' if all(d['cap_sweep'][k]['consistent'] for k in ('3', '5', '10')) else 'no'}); "
                + " / ".join(f"{d['cap_sweep'][k]['paired_diff_if_cap_ignored']:.2f}" for k in ("3", "5", "10"))
                for d in (full["e5"], s["e5"])], chg(["E5"])))
    a, b = full["e6F"], s["e6F"]
    S.append(("E6 (F) corr same [CI]; cross [CI]",
              *[f"{d[V4]['corr_alpha_vs_hardness']:.2f} {c2(d[V4]['corr_ci'])}; "
                f"{d[V5]['corr_alpha_vs_hardness']:.2f} {c2(d[V5]['corr_ci'])}" for d in (a, b)],
              chg(["E6 (F log) corr"])))
    S.append(("E6 (F) same-cross: corr [CI]; precision [CI]",
              *[f"{d['same_minus_cross']['corr']:.2f} {c2(d['same_minus_cross']['corr_ci'])}; "
                f"{d['same_minus_cross']['precision']:+.3f} {c3(d['same_minus_cross']['precision_ci'])}"
                for d in (a, b)], chg(["E6 (F log) same"])))
    a, b = full["e6nfF"], s["e6nfF"]
    S.append(("E6 non-figure (F): corr diff; precision diff",
              *[f"{d['same_minus_cross']['corr']:+.2f} {c2(d['same_minus_cross']['corr_ci'])}; "
                f"{d['same_minus_cross']['precision']:+.3f} {c3(d['same_minus_cross']['precision_ci'])} ({d['tasks']} tasks)"
                for d in (a, b)], chg(["E6 non-figure"])))
    S.append(("E7 trend p (correct; v2 accept)",
              *[f"{d['correct']['p_value']:.2f}; {d['accept_v2']['p_value']:.2f}" for d in (full["e7"], s["e7"])],
              chg(["E7"])))
    a, b = full["e8"][V4], s["e8"][V4]
    S.append(("E8 v4 always-ship: yield, precision diff [CI]",
              *[f"{d['diff_yield']:+.3f} {c3(d['diff_yield_ci'])}, {d['diff_precision']:+.3f} {c3(d['diff_precision_ci'])}"
                for d in (a, b)], chg(["E8 v4 diff_yield ", "E8 v4 diff_precision "])))
    S.append(("E8 v4 thresholded: precision, yield diff [CI]",
              *[f"{d['diff_precision_thresholded']:+.3f} {c3(d['diff_precision_thresholded_ci'])}, "
                f"{d['diff_yield_thresholded']:+.3f} {c3(d['diff_yield_thresholded_ci'])}" for d in (a, b)],
              chg(["E8 v4 diff_precision_thresholded", "E8 v4 diff_yield_thresholded", "E8 v5"])))
    a, b = full["e3"][V4]["3"], s["e3"][V4]["3"]

    def dl(d, pol):
        return f"{d[pol]['delta_yield']:+d} [{round(d[pol]['delta_yield_ci'][0], 1):g}, {round(d[pol]['delta_yield_ci'][1], 1):g}]"
    S.append(("E3 v4 B=3: UNIFORM yield; ADAPTIVE, INDEX(r), ORACLE delta",
              *[f"{d['UNIFORM']['yield']}; {dl(d, 'ADAPTIVE')}, {dl(d, 'INDEX_r')}, {dl(d, 'ORACLE_r')}"
                for d in (a, b)], chg(["E3 v4"])))
    S.append(("E3 v5 INDEX(r) delta; USD budget INDEX(r) v4/v5, ADAPTIVE v4/v5",
              *[f"{dl(x[V5]['3'], 'INDEX_r')}; {x['usd_budget'][V4]['3']['INDEX_r']['delta_yield']:+d}/"
                f"{x['usd_budget'][V5]['3']['INDEX_r']['delta_yield']:+d}, "
                f"{x['usd_budget'][V4]['3']['ADAPTIVE']['delta_yield']:+d}/{x['usd_budget'][V5]['3']['ADAPTIVE']['delta_yield']:+d}"
                for x in (full["e3"], s["e3"])], chg(["E3 v5"])))

    def holm_line(h):
        rej = lambda fam_: ",".join(k for k in ("E4b", "E4c", "E3", "E6", "E8") if h[fam_][k]["reject_at_05"])
        return (f"reject {rej(V4)} (E8 any-diff: {rej(V4 + '|E8_any_difference')}); "
                f"yield-only E8 p_holm {h[V4]['E8']['p_holm']:.2f}")
    S.append(("Holm (v4; v5 identical decisions)", holm_line(hf), holm_line(holm["89_e6FI"]), chg(["Holm"])))
    res["P3e_summary_rows"] = S
    res["P3e_scaffold_89"] = sc89
    res["P3e_holm"] = {k: holm[k] for k in ("89_e6FI", "89_e6F", "full_e6F", "m_holm_crosscheck_89_v4")}
    res["P3e_n"] = {"tasks": 89, "attempts": len(I["rows_fi89"]), "pairs": len(I["rows_fi89"]) // 10,
                    "e4_pairs_intersection": e4_89["pair_set"]["n_pairs_analysed"],
                    "e4_dropped_pairs": e4_89["pair_set"]["dropped_pairs"],
                    "clusters": len({I["pub"][t] for t in {r["task"] for r in I["rows_fi89"]}}),
                    "clusters_full": len(set(I["pub"][t] for t in {r["task"] for r in I["rows_fi"]})),
                    "clusters_removed": sorted(set(I["pub"][t] for t in {r["task"] for r in I["rows_fi"]})
                                               - {I["pub"][t] for t in {r["task"] for r in I["rows_fi89"]}})}
    # ---------------- m5
    res["m5"] = {k: e9[k] for k in e9 if k != "recomputed_vs_stored_FI"}
    res["m5"]["boundary"] = load_part("m5_e9_boundary")
    res["assemble_seconds"] = round(time.time() - t0, 1)
    jsave(os.path.join(OUT, "result.json"), res)
    write_summary(res)
    print("validation_all_agree:", res["validation_all_agree"])
    for k, v in val.items():
        if not v.get("agree"):
            print("  MISMATCH", k, v.get("mismatches", [])[:5])
    return res


def fmt_ci(c, d=3):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def write_summary(res):
    m8 = res["M8"]; e404, e408 = m8["e4_404_intersection"], m8["e4_408_all_pairs"]
    e89a, e89i = m8["e4_89_all_pairs"], m8["e4_89_intersection"]
    und = m8["undefined_attempts_in_FI_log"]
    m5 = res["m5"]; n = res["P3e_n"]
    nv = len(res["validation"]); na = sum(bool(v.get("agree")) for v in res["validation"].values())
    L = ["# T17: exclusions and label noise (REDFLAGS M8, m5, ledger P3-e)\n"]
    mx = max(v.get("max_abs_diff", 0.0) or 0.0 for v in res["validation"].values())
    L.append("**How.** `python3 code/assay_v2_T17.py` from the root (`--jobs 9`: ~3 min wall, "
             f"{sum(res['part_seconds'].values())/60:.0f} CPU-min; parts cached in `parts/`). Production stage "
             "functions on filtered in-memory rows; scratch `results_dir` copies under `scratch/`. Repository "
             "bootstrap 10,000 (seed 7) unless a stage fixes its own count; permutation nulls 300 (seed 11). "
             f"**Validation {na}/{nv} agree** (max abs diff {mx:.0e}): all 11 stages rerun on 102 tasks "
             "reproduce their stored JSON (FI e2 e3 e4 e4b e4c e5 e7 e8 e6; F e6 e6nf); the all-pairs E4 code with "
             "every mask on reproduces e4.json + e4table.json (estimate, null, CI, per-check rows); 89-task "
             "E4/E4b/E4c/E6/E8 reproduce robust89.json; scaffold code reproduces results/e11.json (FI); "
             "stage_holm reproduces holm.json; stage_e9 reproduces e9.json."
             + ("" if na == nv else " **SOME CHECKS FAILED, see result.json.**") + "\n")
    L.append("## 1. M8: why four pairs drop, and E4 on all 408\n")
    parts = []
    for u in und:
        rec = [r for r in u["rejudge_records_for_this_model"] if r["cond"] == "FI"][0]
        fr = [r for r in u["rejudge_records_for_this_model"] if r["cond"] == "F"]
        parts.append(f"`{u['pair']}|{u['attempt']}` **{u['check'][:2]}**, gold {'correct' if u['correct'] else 'wrong'}, "
                     f"{rec['tokens'] - rec['prompt_tokens']:,} tokens out (F: {fr[0]['accept']}/{fr[0]['score']})")
    L.append("Each dropped pair has exactly one undefined call: **Claude Sonnet 5 judging with images shown "
             "(condition FI)**, a figure task, reply without a score (`undefined_reason: \"no score in judge "
             "reply: ...\"`): " + "; ".join(parts) + " (F-condition verdicts exist but are never substituted). So v4 (same-family) is undefined on a4|32 and v5 "
             "(cross-family) on a1|61, a2|66, a2|75 -- the brief had the labels swapped: v4 is defined on 407 "
             "pairs, v5 on 405, v1/v2/v6 on 408 (v2 = True on those attempts, so v6 is defined). "
             "`dropped_per_verifier` in e4.json counts pairs where a check *is* defined but another is not. "
             "A fifth undefined call (a3|79|10, F, Sonnet) never reaches the FI log: its FI verdict is defined.\n")
    L.append("All-pairs E4: strata cut once on all pairs (leave-one-agent-out key), each check's cells on its own "
             "defined pairs; perpair, split same, K = 10, 25 cells; joint within-pair permutation null; 10,000 "
             "repository resamples, strata re-cut per draw as in `stage_e4table`.\n")
    L.append("| pairs | diff | 95% CI | null 95% | OLS slope [null] | verdict |\n|---|---|---|---|---|---|")
    for nm, e in (("404 intersection (Table 2)", e404), ("**408, all defined**", e408),
                  ("89 tasks, intersection 353", e89i), (f"89 tasks, all defined {e89a['n_pairs']}", e89a)):
        L.append(f"| {nm} | {e['paired_diff']:+.3f} | {fmt_ci(e['paired_diff_ci'])} | {fmt_ci(e['null_ci'])} | "
                 f"{e['ols_slope']:.2f} {fmt_ci(e['ols_slope_null_ci'], 2)} | "
                 f"{'inside null' if e['consistent_with_null'] else 'OUTSIDE null'} |")
    L.append("\nPer check at 408: " + ", ".join(
        f"{v[:2]} {d['paired_diff']:+.3f} (n={d['n_pairs']})" for v, d in e408["per_check"].items())
             + f". **Verdict:** restoring the 4 pairs moves the pooled difference by "
             f"{m8['delta_408_minus_404']:+.3f}; it stays inside its null, and the exclusion is immaterial.\n")
    L.append("## 2. P3-e: every main analysis without the 13 reference-fail tasks\n")
    L.append(f"Removed: {', '.join(res['inputs']['reference_fails'])}. Left: {n['attempts']:,} attempts, "
             f"{n['pairs']} pairs, {n['clusters']} of {n['clusters_full']} clusters (removed entirely: "
             f"{', '.join(n['clusters_removed'])}). FI log throughout; E6/E6nf on the F log. 89-task E4 CI "
             f"from the validated all-pairs code. Full {len(res['P3e_table'])}-row table in `result.json` (`P3e_table`).\n")
    L.append("| quantity | 102 tasks | 89 tasks | changes? |\n|---|---|---|---|")
    for q, a, b, ch in res["P3e_summary_rows"]:
        L.append(f"| {q} | {a} | {b} | {ch} |")
    chg = res["P3e_any_conclusion_changes"]
    L.append("\n**Verdict:** every decision-level conclusion survives (margins identified, scaffold effect, E4 "
             "inside its null, E4b regressive, E4c consistent, cap sweep, E6 family difference null, E8 pattern, "
             "E3 gains, Holm decisions). Flagged rows: " + "; ".join(chg) + ". The only change is "
             "descriptive: the paper's \"both correlations are negative\" holds at 89 tasks for the same-family "
             "judge only (cross-family -0.09, interval covers 0). Levels move as expected on easier tasks "
             "(alpha up ~0.05, E4c rate 0.100 to 0.128).\n")
    c = m5["review_vs_selections"]; b = m5["boundary"]
    L.append("## 3. m5: how the E9 sample is drawn, and which sample was reviewed\n")
    L.append(
        "`stage_e9`; one rng `default_rng(9)` serves both samples. *Accepted-but-wrong:* for v4 then v5, the "
        "pool is every wrong attempt that judge accepted, in log order; one `rng.permutation` of it is walked, "
        "taking an attempt if its agent has quota left and its task is unused by either judge. Quota per judge: "
        "2 per agent plus 2 extras rotating with the judge (agent i if (i - 2j) mod 4 < 2), so a1, a2 get 3 "
        "under v4 and a3, a4 under v5: 5 per agent, 20 distinct tasks. *Abandoned-first:* under v4 each team "
        "orders the tasks by INDEX(r-hat) (r-hat desc., eta/alpha cross-fitted on other repositories; then q-hat "
        "desc.; then a seeded draw `default_rng([9, 1])`, which orders "
        f"{min(b['tasks_tied_on_rhat_and_q_per_team'].values())}-{max(b['tasks_tied_on_rhat_and_q_per_team'].values())} "
        "tied tasks per team); positions are averaged over the 4 teams and the 20 largest taken (a mean-rank tie "
        f"would go to task-id order; none at the cut, {b['rank_20th']:.2f} vs {b['rank_21st']:.2f}). Budget 3 "
        "only sets the reported `teams_serving_at_budget_3`. Each task's example is drawn by the same rng from "
        "its correct-but-rejected attempts (else any attempt).\n")
    L.append(
        f"Rerun on the FI rows, `stage_e9` reproduces `results_e11FI/e9.json` exactly (both lists identical). "
        f"The 40 reviewed items in `results/e9_review_e11.json` are this FI selection: "
        f"{c['FI_recomputed']['accepted_wrong_key_matches']}/20 accepted-wrong keys and "
        f"{c['FI_recomputed']['abandoned_task_matches']}/20 abandoned tasks, same order, "
        f"{c['FI_recomputed']['abandoned_example_key_matches']}/20 example attempts, accepted-by sets agree. "
        f"They are not the logging-pass selection (`results/e9.json`: {c['E1_logging_pass']['accepted_wrong_key_matches']}/20 "
        f"keys, {c['E1_logging_pass']['abandoned_task_matches']}/20 tasks) nor the F one "
        f"({c['F_stored']['accepted_wrong_key_matches']}/20, {c['F_stored']['abandoned_task_matches']}/20). "
        f"{m5['n_reference_fail_tasks_in_FI_abandoned']} of the 20 abandoned and "
        f"{m5['n_reference_fail_tasks_in_FI_accepted_wrong']} of the 20 accepted-wrong tasks are reference-fail tasks. "
        f"**Flag:** {m5['fi_selection_figure_tasks']} of the 20 accepted-wrong items are figure tasks (the review "
        "agrees); the paper's \"eleven are figures\" counts only the A3 codes (11), so four figure tasks coded "
        "A2/A6 are missing from that sentence.\n")
    L.append("## Caveats\n")
    L.append("- The all-pairs E4 is not a production stage; its only change is the per-check mask, and with "
             "every mask on it is bit-identical to `M.e4_cells`/`M.e4_null_permutation`. Its permutation draws "
             "differ from the 404-pair run because the permutation matrix has 408 rows.\n"
             "- E3 counts at 89 tasks cover 356 pairs, not 408: compare deltas and signs, not levels. Holm at 89 "
             "reads the FI-log E6, as `stage_holm` does on the full data; a variant with the F-log E6 (the "
             "paper's E6) gives the same decisions (result.json `P3e_holm`).\n"
             "- E9's qualitative codes were not re-coded here; only the selection was checked.\n")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=sorted(PARTS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    os.makedirs(PARTS_DIR, exist_ok=True)
    if args.part:
        run_part(args.part, args.force)
        return
    if not args.assemble:
        names = ORDER_HEAVY_FIRST
        if args.jobs > 1:
            run_parallel(names, args.jobs, args.force)
            run_parallel(["holm"], 1, args.force)
        else:
            for n in names + ["holm"]:
                run_part(n, args.force)
    prev = jload(os.path.join(OUT, "result.json")) if os.path.exists(os.path.join(OUT, "result.json")) else None
    res = assemble()
    if prev is not None:
        a = {k: v for k, v in rt(res).items() if k not in ("assemble_seconds",)}
        b = {k: v for k, v in prev.items() if k not in ("assemble_seconds",)}
        mism, _ = compare(a, b)
        print("re-assembled result.json matches the previous one:", not mism, mism[:5])


if __name__ == "__main__":
    main()
