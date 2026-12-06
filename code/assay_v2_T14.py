#!/usr/bin/env python3
"""
assay_v2_T14.py -- T14 (REDFLAGS M3, M4, M5 / ledger P1-a): uncertainty and
effect sizes for the forfeiture (E4b) results.

    python3 code/assay_v2_T14.py            # from the project root

Reads only canonical inputs (results_e11FI/attempts.jsonl = PRIMARY, plus
results_e11F/ and results/ logs for robustness, data/task_to_repository.json,
stored results_*/e4b.json, results_e11FI/e5.json). Writes only
results_v2/T14/{result.json, summary.md, stage_e4b_rerun.json}.

Sections
  0  validation   -- P.stage_e4b rerun vs stored results_e11FI/e4b.json (same
                     code path), bootstrap draw generator == P.cluster_bootstrap_p,
                     own implementations == M.e4b_profile, pooled K=10 ==
                     e5.json negative control (threshold 50 == logged accept bit).
  1  M4 / P1-a    -- per-stratum 95% repository-bootstrap CIs for measured,
                     predicted W and ship_err; two variants: strata FIXED from
                     the full-data cut, and strata RE-CUT inside each resample
                     (as e4b_profile(idx=...) does). Hardest-minus-easiest.
                     Stored slope CIs (v5, v1 omitted in the paper).
  2  M3           -- slopes with x = stratum mean of the leave-one-agent-out key.
  3  M5           -- pooled forfeiture at K = 3, 5, 10 with CIs.
  4  ties         -- sensitivity of the stratum cut to the tie order of the key.
  5  robustness   -- stratum W point estimates on the results_e11F and E1 logs.
  6  paper table.

Nothing here edits production code or canonical inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402

OUT = os.path.join(ROOT, "results_v2", "T14")
PRIMARY_CFG = "configs/production/e11FI.yaml"
ROBUST_CFGS = {"results_e11F": "configs/production/e11F.yaml", "results_E1": "configs/production/default.yaml"}
TOL = 1e-9
CHECKS_SHORT = {"v1_executes": "v1", "v2_schema": "v2", "v4_judge_same_family": "v4",
                "v5_judge_cross_family": "v5", "v6_schema_or_cross": "v6"}
N_TIE_PERM = 1000


# --------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    os.replace(tmp, path)


def ci(a):
    """Same summary as P.cluster_bootstrap_p: nan-mean and nan-quantiles."""
    a = np.asarray(a, float)
    f = a[np.isfinite(a)]
    p = float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))) if len(f) else float("nan")
    return {"mean": float(np.nanmean(a)), "ci": [float(np.nanquantile(a, .025)),
                                                 float(np.nanquantile(a, .975))],
            "sign_p": p, "n_nonfinite": int((~np.isfinite(a)).sum())}


def boot_draws(pairs, pub, n_boot, seed):
    """Exactly the index generation of P.cluster_bootstrap_p (same rng calls)."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, (_, task) in enumerate(pairs):
        groups[pub[task]].append(i)
    keys = sorted(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        out.append(np.array([i for k in pick for i in groups[keys[k]]]))
    return out, len(keys)


def ols_slope(x, y):
    """The _slope rule of M.e4b_profile."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def cut(key, idx, S):
    """The stratum cut of M.e4b_profile (positions into idx)."""
    order = np.argsort(np.asarray(key, dtype=float)[idx], kind="stable")
    return [st for st in np.array_split(order, S) if len(st) > 0]


def compare(a, b, path="", out=None):
    """Recursive numeric comparison; returns list of (path, absdiff or 'MISMATCH')."""
    if out is None:
        out = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append((path + "/keys", "MISMATCH"))
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append((path + "/len", "MISMATCH"))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append((path, "MISMATCH"))
    elif a is None or b is None:
        if not (a is None and b is None):
            fa = float("nan") if a is None else float(a)
            fb = float("nan") if b is None else float(b)
            if not (np.isnan(fa) and np.isnan(fb)):
                out.append((path, "MISMATCH"))
    else:
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            out.append((path, 0.0))
        else:
            out.append((path, abs(fa - fb)))
    return out


def summarize_cmp(diffs):
    mism = [p for p, d in diffs if d == "MISMATCH"]
    num = [d for _, d in diffs if d != "MISMATCH"]
    mx = max(num) if num else 0.0
    return {"n_compared": len(diffs), "max_abs_diff": mx, "mismatches": mism[:20],
            "pass": bool(not mism and mx < TOL)}


# --------------------------------------------------------------------------
def per_pair_arrays(corr, acc, K):
    """Per-pair numerators/denominators of the stratum ratios in M.e4b_profile."""
    N = corr.shape[1]
    ac = acc & corr
    return {"real": M._replay_many(acc, K),
            "ref": M._replay_many(ac, K),
            "eq": M.expected_attempts_unbiased(acc.sum(1), N, K),
            "er": M.expected_attempts_unbiased(ac.sum(1), N, K),
            "accn": acc[:, :K].sum(1).astype(float),
            "ca": ac[:, :K].sum(1).astype(float)}


def ratios_from_sums(s):
    """measured, predicted, ship_err from (weighted) sums; arrays broadcast."""
    with np.errstate(divide="ignore", invalid="ignore"):
        meas = np.where(s["ref"] > 0, 1.0 - s["real"] / s["ref"], np.nan)
        pred = np.where(s["er"] > 0, 1.0 - s["eq"] / s["er"], np.nan)
        ship = np.where(s["accn"] > 0, 1.0 - s["ca"] / s["accn"], np.nan)
    return meas, pred, ship


def count_matrix(draws, P_):
    Cn = np.zeros((len(draws), P_), float)
    for b, idx in enumerate(draws):
        Cn[b] = np.bincount(idx, minlength=P_)
    return Cn


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-stage-e4b", action="store_true",
                    help="reuse results_v2/T14/stage_e4b_rerun.json if present "
                         "(default: rerun P.stage_e4b, ~1 min)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    timing = {}
    R = {"task": "T14 (REDFLAGS M3, M4, M5 / ledger P1-a)",
         "command": "python3 code/assay_v2_T14.py",
         "status": "running", "sections_done": []}

    def checkpoint(section):
        R["sections_done"].append(section)
        timing[section] = round(time.time() - t0, 1)
        R["timing_s_cumulative"] = timing
        save_json(R, os.path.join(OUT, "result.json"))
        print(f"[{time.time() - t0:7.1f}s] {section} done", flush=True)

    cfg = P.load_config(PRIMARY_CFG)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    bs = cfg["analysis"]["bootstrap"]
    B, SEED = bs["resamples"], bs["seed"]
    pairs, corr, checks, key = P._crossed_inputs(cfg, rows)
    names = list(checks)
    Pn, N = corr.shape
    R["inputs"] = {
        "config": PRIMARY_CFG, "log": cfg["logging"]["out"],
        "log_sha256": sha256(cfg["logging"]["out"]),
        "publication_map": cfg["portfolio"]["publication_map"],
        "stored_e4b": "results_e11FI/e4b.json",
        "stored_e4b_sha256": sha256("results_e11FI/e4b.json"),
        "n_pairs": Pn, "attempts_per_pair": N, "K": K, "strata": S,
        "bootstrap": {"resamples": B, "seed": SEED, "unit": "repository (publication map)"},
        "checks": names}
    stored = json.load(open("results_e11FI/e4b.json"))

    # ------------------------------------------------------------------ 0
    val = {}
    rerun_path = os.path.join(OUT, "stage_e4b_rerun.json")
    if args.reuse_stage_e4b and os.path.exists(rerun_path):
        rerun = json.load(open(rerun_path))
        val["stage_e4b_rerun_source"] = "cached " + rerun_path
    else:
        ts = time.time()
        rerun = jsonable(P.stage_e4b(cfg, rows, pub))
        save_json(rerun, rerun_path)
        val["stage_e4b_rerun_source"] = f"P.stage_e4b rerun now ({time.time() - ts:.0f}s)"
    val["stage_e4b_vs_stored_e4b_json"] = summarize_cmp(compare(rerun, stored))
    if not val["stage_e4b_vs_stored_e4b_json"]["pass"]:
        R["validation"] = val
        R["status"] = "FAILED validation: stage_e4b rerun does not reproduce stored e4b.json"
        save_json(R, os.path.join(OUT, "result.json"))
        raise SystemExit(R["status"])
    R["validation"] = val
    checkpoint("validation_stage_e4b")

    # bootstrap draws (identical to P.cluster_bootstrap_p) and a direct check
    draws, n_clusters = boot_draws(pairs, pub, B, SEED)
    stat = lambda idx: float(np.sum(np.sqrt(idx + 1.0)) / len(idx))  # noqa: E731
    ref_cb = P.cluster_bootstrap_p(pairs, pub, stat, B, SEED)
    mine = np.array([stat(d) for d in draws])
    mine_cb = (float(np.nanmean(mine)), float(np.nanquantile(mine, .025)),
               float(np.nanquantile(mine, .975)))
    dmax = max(abs(a - b) for a, b in zip(ref_cb[:3], mine_cb))
    val["draw_generator_equals_cluster_bootstrap_p"] = {"max_abs_diff": dmax,
                                                        "pass": bool(dmax < TOL),
                                                        "n_clusters": n_clusters}
    assert dmax < TOL, "bootstrap draw generator differs from P.cluster_bootstrap_p"

    # full-data profile (production code) and own cut
    prof_full = M.e4b_profile(corr, checks, key, S, K)
    strata_full = cut(key, np.arange(Pn), S)
    lab = np.empty(Pn, int)
    for s, st in enumerate(strata_full):
        lab[st] = s
    own = corr[:, :K].sum(1).astype(float)
    agents_by_stratum = [dict(Counter(pairs[i][0] for i in st)) for st in strata_full]

    # ------------------------------------------------------------------ 1a RE-CUT draws
    ts = time.time()
    recut = {v: {q: np.full((B, S), np.nan) for q in ("measured", "predicted", "ship_err", "p")}
             for v in names}
    xkey_rc = np.full((B, S), np.nan)
    slopes_rc = {v: {q: np.full(B, np.nan) for q in
                     ("measured", "predicted", "ship_err",
                      "measured_loao", "predicted_loao", "ship_err_loao")} for v in names}
    n_fail = 0
    cut_mismatch = 0.0
    for b, idx in enumerate(draws):
        try:
            prof = M.e4b_profile(corr, checks, key, S, K, idx=idx)
        except Exception:
            n_fail += 1
            continue
        sts = cut(key, idx, S)
        kx = np.array([key[idx][st].mean() for st in sts])
        px = np.array([corr[idx][st][:, :K].mean() for st in sts])
        xkey_rc[b, :len(sts)] = kx
        for v in names:
            rws = prof[v]["strata"]
            for q in ("measured", "predicted", "ship_err", "p"):
                recut[v][q][b, :len(rws)] = [r[q] for r in rws]
            cut_mismatch = max(cut_mismatch, float(np.max(np.abs(px - recut[v]["p"][b, :len(rws)]))))
            for q in ("measured", "predicted", "ship_err"):
                slopes_rc[v][q][b] = prof[v][f"slope_{q}"]
                slopes_rc[v][q + "_loao"][b] = ols_slope(kx, [r[q] for r in rws])
    timing["recut_loop_s"] = round(time.time() - ts, 1)
    val["recut_draw_failures"] = n_fail
    val["own_cut_equals_e4b_profile_cut_max_abs_diff_p"] = cut_mismatch
    assert cut_mismatch < TOL

    # stored slope CIs reproduced from these draws (same draws, same function)
    slope_ci_check = {}
    for v in names:
        for q in ("measured", "predicted", "ship_err"):
            c = ci(slopes_rc[v][q])
            d = max(abs(c["ci"][0] - stored[v][f"slope_{q}_ci"][0]),
                    abs(c["ci"][1] - stored[v][f"slope_{q}_ci"][1]),
                    abs(c["sign_p"] - stored[v][f"slope_{q}_p"]))
            slope_ci_check[f"{v}/{q}"] = d
    mx = max(slope_ci_check.values())
    val["recut_draws_reproduce_stored_slope_cis"] = {"max_abs_diff": mx, "pass": bool(mx < TOL)}
    assert mx < TOL, slope_ci_check

    # ------------------------------------------------------------------ 1a FIXED membership
    ts = time.time()
    Cn = count_matrix(draws, Pn)                                   # B x P
    ind = np.zeros((Pn, S))
    ind[np.arange(Pn), lab] = 1.0
    wsum = Cn @ ind                                                # B x S pair counts
    kx_fixed = (Cn @ (ind * key[:, None])) / np.where(wsum > 0, wsum, np.nan)
    px_fixed = (Cn @ (ind * own[:, None])) / np.where(wsum > 0, wsum * K, np.nan)
    pp = {v: per_pair_arrays(corr, checks[v], K) for v in names}
    fixed = {}
    fixed_full_diff = 0.0
    for v in names:
        sums = {q: Cn @ (ind * pp[v][q][:, None]) for q in pp[v]}
        meas, pred, ship = ratios_from_sums(sums)
        fixed[v] = {"measured": meas, "predicted": pred, "ship_err": ship, "p": px_fixed}
        full = {q: ind.T @ pp[v][q] for q in pp[v]}
        fm, fp_, fs = ratios_from_sums(full)
        for s in range(S):
            r = prof_full[v]["strata"][s]
            fixed_full_diff = max(fixed_full_diff, abs(fm[s] - r["measured"]),
                                  abs(fp_[s] - r["predicted"]), abs(fs[s] - r["ship_err"]),
                                  abs((ind[:, s] @ own) / (ind[:, s].sum() * K) - r["p"]))
    val["fixed_membership_full_data_equals_e4b_profile_max_abs_diff"] = fixed_full_diff
    assert fixed_full_diff < TOL

    def fixed_slope(xm, ym):
        xm = np.asarray(xm)
        ym = np.asarray(ym)
        xc = xm - xm.mean(1, keepdims=True)
        yc = ym - ym.mean(1, keepdims=True)
        return (xc * yc).sum(1) / (xc ** 2).sum(1)

    timing["fixed_s"] = round(time.time() - ts, 1)

    # tables
    strata_ci = {}
    hme = {}
    for v in names:
        rowsv = []
        for s in range(S):
            r = prof_full[v]["strata"][s]
            row = {"stratum": s + 1, "n_pairs": r["n_pairs"], "p_own": r["p"],
                   "loao_key_mean": float(key[strata_full[s]].mean()),
                   "agents": agents_by_stratum[s]}
            for q in ("measured", "predicted", "ship_err"):
                row[q] = r[q]
                row[q + "_ci_fixed"] = ci(fixed[v][q][:, s])["ci"]
                row[q + "_ci_recut"] = ci(recut[v][q][:, s])["ci"]
                row[q + "_boot_mean_fixed"] = ci(fixed[v][q][:, s])["mean"]
                row[q + "_boot_mean_recut"] = ci(recut[v][q][:, s])["mean"]
            rowsv.append(row)
        strata_ci[v] = rowsv
        h = {}
        for q in ("measured", "predicted"):
            pt = prof_full[v]["strata"][0][q] - prof_full[v]["strata"][S - 1][q]
            cf = ci(fixed[v][q][:, 0] - fixed[v][q][:, S - 1])
            cr = ci(recut[v][q][:, 0] - recut[v][q][:, S - 1])
            h[q] = {"hardest": prof_full[v]["strata"][0][q],
                    "easiest": prof_full[v]["strata"][S - 1][q],
                    "diff": pt, "diff_ci_fixed": cf["ci"], "diff_sign_p_fixed": cf["sign_p"],
                    "diff_ci_recut": cr["ci"], "diff_sign_p_recut": cr["sign_p"],
                    "hardest_ci_above_easiest_ci_fixed": bool(
                        rowsv[0][q + "_ci_fixed"][0] > rowsv[S - 1][q + "_ci_fixed"][1]),
                    "hardest_ci_above_easiest_ci_recut": bool(
                        rowsv[0][q + "_ci_recut"][0] > rowsv[S - 1][q + "_ci_recut"][1])}
        hme[v] = h
    R["strata_ci"] = strata_ci
    R["hardest_minus_easiest"] = hme
    ov = {}
    for a_, b_ in (("v1_executes", "v2_schema"), ("v1_executes", "v6_schema_or_cross")):
        ta, tb = M._replay_many(checks[a_], K), M._replay_many(checks[b_], K)
        ov[f"{CHECKS_SHORT[a_]}_vs_{CHECKS_SHORT[b_]}"] = {
            "share_pairs_same_stopping_time_by_stratum":
                [float((ta[st] == tb[st]).mean()) for st in strata_full],
            "share_attempts_same_bit_by_stratum":
                [float((checks[a_][st] == checks[b_][st]).mean()) for st in strata_full]}
    R["check_overlap"] = ov
    R["stored_slope_cis"] = {v: {q: {"slope": stored[v][f"slope_{q}"],
                                     "ci": stored[v][f"slope_{q}_ci"],
                                     "sign_p": stored[v][f"slope_{q}_p"]}
                                 for q in ("measured", "predicted", "ship_err")}
                             for v in names}
    R["stored_slope_cis_note"] = ("x = stratum pooled OWN success rate; strata re-cut in each "
                                  "resample; values from results_e11FI/e4b.json, reproduced "
                                  "exactly by the rerun (validation). The paper prints the CI "
                                  "only for v4.")
    checkpoint("M4_strata_ci")

    # ------------------------------------------------------------------ 2 M3
    m3 = {}
    for v in names:
        rws = prof_full[v]["strata"]
        kx = np.array([rr["loao_key_mean"] for rr in strata_ci[v]])
        px = np.array([rr["p"] for rr in rws])
        d = {"x_range_own_p": [float(px.min()), float(px.max())],
             "x_range_loao_key": [float(kx.min()), float(kx.max())]}
        for xname, xs, suffix in (("own_p", px, ""), ("loao_key", kx, "_loao")):
            e = {}
            for q in ("measured", "predicted", "ship_err"):
                pt = ols_slope(xs, [rr[q] for rr in rws])
                c = ci(slopes_rc[v][q + suffix])
                xf = px_fixed if xname == "own_p" else kx_fixed
                cf = ci(fixed_slope(xf, fixed[v][q]))
                e[q] = {"slope": pt, "ci_recut": c["ci"], "sign_p_recut": c["sign_p"],
                        "ci_fixed": cf["ci"], "regressive_recut": bool(c["ci"][1] < 0)}
            dd = ci(slopes_rc[v]["measured" + suffix] - slopes_rc[v]["predicted" + suffix])
            ddf = ci(fixed_slope(xf, fixed[v]["measured"]) - fixed_slope(xf, fixed[v]["predicted"]))
            e["measured_minus_predicted"] = {
                "diff": e["measured"]["slope"] - e["predicted"]["slope"],
                "ci_recut": dd["ci"], "ci_fixed": ddf["ci"],
                "ci_contains_0_recut": bool(dd["ci"][0] <= 0 <= dd["ci"][1])}
            d[xname] = e
        d["ratio_loao_over_own_p_measured_slope"] = (d["loao_key"]["measured"]["slope"]
                                                     / d["own_p"]["measured"]["slope"])
        d["own_p_matches_stored"] = bool(
            abs(d["own_p"]["measured"]["slope"] - stored[v]["slope_measured"]) < TOL
            and abs(d["own_p"]["predicted"]["slope"] - stored[v]["slope_predicted"]) < TOL)
        d["survives"] = bool(d["loao_key"]["measured"]["regressive_recut"]
                             and d["loao_key"]["predicted"]["regressive_recut"]
                             and d["loao_key"]["measured_minus_predicted"]["ci_contains_0_recut"])
        m3[v] = d
    R["M3_loao_x"] = m3
    R["M3_decision"] = {
        "all_checks_survive": bool(all(m3[v]["survives"] for v in names)),
        "rule": ("survives = measured and predicted slopes (x = stratum mean LOAO key) both have "
                 "95% re-cut bootstrap CI entirely < 0 AND the CI of (measured - predicted) "
                 "contains 0")}
    checkpoint("M3")

    # ------------------------------------------------------------------ 3 M5 pooled
    m5 = {}
    pooled_val = 0.0
    for k in (3, 5, 10):
        prof1 = M.e4b_profile(corr, checks, key, 1, k)
        mk = {}
        for v in names:
            a = per_pair_arrays(corr, checks[v], k)
            sums_b = {q: Cn @ a[q] for q in a}
            mb, pb, sb = ratios_from_sums(sums_b)
            mf, pf, sf = ratios_from_sums({q: a[q].sum() for q in a})
            r1 = prof1[v]["strata"][0]
            pooled_val = max(pooled_val, abs(float(mf) - r1["measured"]),
                             abs(float(pf) - r1["predicted"]), abs(float(sf) - r1["ship_err"]))
            cm, cp, cs, cd = ci(mb), ci(pb), ci(sb), ci(mb - pb)
            mk[v] = {"n_pairs": Pn,
                     "measured": float(mf), "measured_ci": cm["ci"],
                     "predicted": float(pf), "predicted_ci": cp["ci"],
                     "one_minus_precision": float(sf), "one_minus_precision_ci": cs["ci"],
                     "measured_minus_predicted": float(mf - pf),
                     "measured_minus_predicted_ci": cd["ci"]}
        m5[f"K{k}"] = mk
    R["M5_pooled"] = m5
    R["M5_note"] = ("measured = 1 - sum real / sum reference stopping times over the first K "
                    "logged attempts; predicted = per-pair unbiased E(.,K) from counts over all "
                    "N=10 attempts (e4b_profile convention); 1 - precision = attempt-pooled over "
                    "the first K attempts (e4b_profile ship_err convention).")
    val["pooled_equals_e4b_profile_one_stratum_max_abs_diff"] = pooled_val
    assert pooled_val < TOL
    e5 = json.load(open("results_e11FI/e5.json"))["negative_control"]
    e5d = 0.0
    for j, v in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
        r50 = [r for r in e5[j] if r["threshold"] == 50][0]
        e5d = max(e5d, abs(r50["withdrawal_measured"] - m5["K10"][v]["measured"]),
                  abs(r50["withdrawal_predicted"] - m5["K10"][v]["predicted"]))
    val["pooled_K10_v4_v5_equal_e5_negative_control_threshold50"] = {
        "max_abs_diff": e5d, "pass": bool(e5d < TOL),
        "note": "judge score >= 50 reproduces the logged v4/v5 accept bit on all 404x10 attempts"}
    assert e5d < TOL
    checkpoint("M5")

    # ------------------------------------------------------------------ 4 tie sensitivity
    rng = np.random.default_rng(SEED)
    tie = {v: {"s1": [], "s2": [], "s5": [], "slope": [], "slope_loao": []} for v in names}
    for _ in range(N_TIE_PERM):
        perm = rng.permutation(Pn)          # random tie order; strata cut on key[perm]
        prof = M.e4b_profile(corr, checks, key, S, K, idx=perm)
        sts = cut(key, perm, S)
        kx = np.array([key[perm][st].mean() for st in sts])
        for v in names:
            rws = prof[v]["strata"]
            tie[v]["s1"].append(rws[0]["measured"])
            tie[v]["s2"].append(rws[1]["measured"])
            tie[v]["s5"].append(rws[-1]["measured"])
            tie[v]["slope"].append(prof[v]["slope_measured"])
            tie[v]["slope_loao"].append(ols_slope(kx, [r["measured"] for r in rws]))
    tie_out = {}
    for v in names:
        tie_out[v] = {}
        for q, arr in tie[v].items():
            a = np.array(arr, float)
            tie_out[v][q] = {"mean": float(a.mean()), "min": float(a.min()),
                             "max": float(a.max()),
                             "p2.5_p97.5": [float(np.quantile(a, .025)),
                                            float(np.quantile(a, .975))]}
        zero = key == 0
        a0 = per_pair_arrays(corr, checks[v], K)
        tie_out[v]["all_key0_pairs_measured"] = float(1 - a0["real"][zero].sum() / a0["ref"][zero].sum())
    R["tie_sensitivity"] = {
        "n_key_eq_0": int((key == 0).sum()),
        "note": ("the LOAO key is 0 for many pairs; the stable sort breaks ties by logged "
                 "(agent, task) order, so stratum 1 holds only a1-a3 key-0 pairs and all a4 "
                 "key-0 pairs fall into stratum 2. Here ties are broken at random "
                 f"({N_TIE_PERM} permutations, seed {SEED}); measured W of strata 1, 2, 5 "
                 "and the measured slopes."),
        "agents_by_stratum": agents_by_stratum, "per_check": tie_out}
    checkpoint("tie_sensitivity")

    # ------------------------------------------------------------------ 5 robustness logs
    rob = {}
    for tag, cpath in ROBUST_CFGS.items():
        try:
            c2 = P.load_config(cpath)
            r2, pub2 = P.load_log(c2["logging"]["out"], c2["portfolio"]["publication_map"])
            K2, S2 = c2["analysis"]["persistence_limit"], c2["analysis"]["strata"]
            p2, corr2, chk2, key2 = P._crossed_inputs(c2, r2)
            pr2 = M.e4b_profile(corr2, chk2, key2, S2, K2)
            st2 = cut(key2, np.arange(len(p2)), S2)
            kx2 = np.array([key2[st].mean() for st in st2])
            d2 = {"config": cpath, "log": c2["logging"]["out"],
                  "log_sha256": sha256(c2["logging"]["out"]), "n_pairs": len(p2),
                  "K": K2, "strata": S2, "checks": {}}
            sp = os.path.join(c2["outputs"]["results_dir"], "e4b.json")
            st_json = json.load(open(sp)) if os.path.exists(sp) else None
            diffs = []
            for v in chk2:
                rws = pr2[v]["strata"]
                d2["checks"][v] = {
                    "strata": [{"stratum": i + 1, "n_pairs": r["n_pairs"], "p_own": r["p"],
                                "loao_key_mean": float(kx2[i]), "measured": r["measured"],
                                "predicted": r["predicted"], "ship_err": r["ship_err"]}
                               for i, r in enumerate(rws)],
                    "slope_measured": pr2[v]["slope_measured"],
                    "slope_predicted": pr2[v]["slope_predicted"],
                    "slope_measured_loao": ols_slope(kx2, [r["measured"] for r in rws]),
                    "slope_predicted_loao": ols_slope(kx2, [r["predicted"] for r in rws]),
                    "hardest_minus_easiest_measured": rws[0]["measured"] - rws[-1]["measured"]}
                if st_json is not None and v in st_json:
                    diffs += compare(rws, st_json[v]["strata"], f"{v}/strata")
                    for q in ("measured", "predicted", "ship_err"):
                        diffs += compare(pr2[v][f"slope_{q}"], st_json[v][f"slope_{q}"],
                                         f"{v}/slope_{q}")
                    d2["checks"][v]["stored_slope_measured_ci"] = st_json[v]["slope_measured_ci"]
            d2["point_estimates_vs_stored_e4b_json"] = (summarize_cmp(diffs) if st_json
                                                        else "no stored e4b.json")
            rob[tag] = d2
        except SystemExit as e:
            rob[tag] = {"config": cpath, "error": str(e)}
    R["robustness_logs"] = rob
    val["robustness_logs_point_estimates_vs_stored"] = {
        t: (d.get("point_estimates_vs_stored_e4b_json") if "error" not in d else d["error"])
        for t, d in rob.items()}
    checkpoint("robustness_logs")

    # ------------------------------------------------------------------ 6 paper table
    variant = "fixed"   # recommendation; see summary.md and R["recommendation"]
    table = []
    for v in names:
        row = {"check": CHECKS_SHORT[v]}
        for s in range(S):
            rr = strata_ci[v][s]
            row[f"s{s + 1}"] = {"measured": rr["measured"],
                                "ci": rr[f"measured_ci_{variant}"],
                                "ci_other_variant": rr["measured_ci_fixed" if variant == "recut"
                                                       else "measured_ci_recut"],
                                "predicted": rr["predicted"]}
        pk = m5["K10"][v]
        row["pooled_K10"] = {"measured": pk["measured"], "ci": pk["measured_ci"],
                             "predicted": pk["predicted"], "predicted_ci": pk["predicted_ci"],
                             "one_minus_precision": pk["one_minus_precision"],
                             "one_minus_precision_ci": pk["one_minus_precision_ci"]}
        table.append(row)
    R["paper_table"] = {"ci_variant": variant, "rows": table,
                        "stratum_order": "1 = hardest (lowest LOAO key) ... 5 = easiest",
                        "n_pairs_per_stratum": [strata_ci[names[0]][s]["n_pairs"] for s in range(S)]}
    R["recommendation"] = make_recommendation(strata_ci, R["tie_sensitivity"], Pn)
    R["validation"] = val
    R["status"] = "complete"
    R["runtime_s"] = round(time.time() - t0, 1)
    checkpoint("paper_table")
    write_summary(R)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


def make_recommendation(strata_ci, tie, n_pairs):
    s4, s5, s1 = (strata_ci["v4_judge_same_family"], strata_ci["v5_judge_cross_family"],
                  strata_ci["v1_executes"])
    w = lambda c: c[1] - c[0]  # noqa: E731
    slope_moves = max(max(abs(t["slope"]["max"] - t["slope"]["mean"]),
                          abs(t["slope"]["min"] - t["slope"]["mean"]))
                      for t in tie["per_check"].values())
    return (
        "Stratum W: report the FIXED-membership interval (domain estimator: each stratum is the "
        "set of pairs the full-data cut put there; resample repositories, recompute its ratio of "
        f"sums). Reason: {tie['n_key_eq_0']} of {n_pairs} pairs tie at LOAO key 0 and the "
        "full-data cut breaks these ties by agent id, whereas a re-cut resample breaks them in "
        "cluster-pick order, so for strata 1-2 the re-cut distribution is centred on a different "
        "(random-tie-order) quantity (bootstrap mean v4 s1 "
        f"{s4[0]['measured_boot_mean_recut']:.2f} vs point {s4[0]['measured']:.2f}; v5 "
        f"{s5[0]['measured_boot_mean_recut']:.2f} vs {s5[0]['measured']:.2f}) and widened by tie "
        f"noise (v1 s2 width {w(s1[1]['measured_ci_recut']):.2f} re-cut vs "
        f"{w(s1[1]['measured_ci_fixed']):.2f} fixed); fixed intervals are centred on the reported "
        "points. Slopes: keep the stored re-cut intervals (under random tie orders no slope moves "
        f"by more than {slope_moves:.3f}). Re-cut stratum intervals are kept as a sensitivity; no "
        "verdict differs between the two.")


# --------------------------------------------------------------------------
def f2(x, d=2):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def fci(c, d=2):
    return f"[{f2(c[0], d)}, {f2(c[1], d)}]"


def write_summary(R):
    names = R["inputs"]["checks"]
    S = R["inputs"]["strata"]
    val = R["validation"]
    sh = CHECKS_SHORT
    v4, v5, v1 = "v4_judge_same_family", "v5_judge_cross_family", "v1_executes"
    L = ["# T14 -- uncertainty and effect sizes for forfeiture (E4b)", ""]
    L.append(f"**What/how.** `{R['inputs']['log']}` (primary), n = {R['inputs']['n_pairs']} pairs, "
             f"K = {R['inputs']['K']}, {S} strata by the leave-one-agent-out (LOAO) key "
             "(81/81/81/81/80 pairs; s1 = hardest). 95% CIs: repository-cluster bootstrap "
             f"({R['inputs']['bootstrap']['resamples']} resamples, seed "
             f"{R['inputs']['bootstrap']['seed']}, 30 clusters, the draws of "
             "`P.cluster_bootstrap_p`). `python3 code/assay_v2_T14.py`, "
             f"{R['runtime_s']:.0f} s. Details: result.json.")
    L.append("")
    ok = all(d["pass"] for d in (val["stage_e4b_vs_stored_e4b_json"],
                                 val["draw_generator_equals_cluster_bootstrap_p"],
                                 val["recut_draws_reproduce_stored_slope_cis"],
                                 val["pooled_K10_v4_v5_equal_e5_negative_control_threshold50"]))
    ok = ok and all(isinstance(d, dict) and d["pass"] for d in
                    val["robustness_logs_point_estimates_vs_stored"].values())
    L.append(f"**Validation: {'PASS' if ok else 'FAIL'}.** A fresh `P.stage_e4b` run equals "
             f"results_e11FI/e4b.json ({val['stage_e4b_vs_stored_e4b_json']['n_compared']} numbers, "
             f"max |diff| {val['stage_e4b_vs_stored_e4b_json']['max_abs_diff']:.0e}); my draws "
             "reproduce every stored slope CI and p exactly; pooled K=10 v4/v5 equal e5.json "
             "(negative control, threshold 50); e11F and E1 point estimates equal their e4b.json.")
    L.append("")
    L.append("**Table.** Measured W [95% CI, fixed membership] / predicted W. Last column: all "
             "404 pairs, K = 10: measured [CI] (predicted; 1 - precision).")
    L.append("")
    L.append("| check | " + " | ".join(f"s{s + 1}" for s in range(S)) + " | pooled K=10 |")
    L.append("|" + "---|" * (S + 2))
    for row in R["paper_table"]["rows"]:
        cells = [f"{f2(row[f's{s + 1}']['measured'])} {fci(row[f's{s + 1}']['ci'])} / "
                 f"{f2(row[f's{s + 1}']['predicted'])}" for s in range(S)]
        pk = row["pooled_K10"]
        cells.append(f"{f2(pk['measured'])} {fci(pk['ci'])} ({f2(pk['predicted'])}; "
                     f"{f2(pk['one_minus_precision'])})")
        L.append(f"| {row['check']} | " + " | ".join(cells) + " |")
    L.append("")
    hm = R["hardest_minus_easiest"]
    sc = R["strata_ci"][v4]
    above_f = all(hm[v]["measured"]["hardest_ci_above_easiest_ci_fixed"] for v in names)
    above_r = all(hm[v]["measured"]["hardest_ci_above_easiest_ci_recut"] for v in names)
    pmax = max(max(hm[v]["measured"]["diff_sign_p_fixed"], hm[v]["measured"]["diff_sign_p_recut"])
               for v in names)
    L.append(f"**M4.** (a) v4 hardest fifth {f2(sc[0]['measured'])} {fci(sc[0]['measured_ci_fixed'])} "
             f"(re-cut {fci(sc[0]['measured_ci_recut'])}), easiest {f2(sc[-1]['measured'])} "
             f"{fci(sc[-1]['measured_ci_fixed'])} (re-cut {fci(sc[-1]['measured_ci_recut'])}). "
             "(b) Hardest - easiest, fixed / re-cut CI: "
             + "; ".join(f"{sh[v]} {f2(hm[v]['measured']['diff'])} "
                         f"{fci(hm[v]['measured']['diff_ci_fixed'])} / "
                         f"{fci(hm[v]['measured']['diff_ci_recut'])}" for v in names)
             + f" (sign p <= {pmax:.4f}). Hardest-fifth CI entirely above easiest-fifth CI: "
             f"{'all five checks' if above_f else 'NOT all checks'} (fixed), "
             f"{'all five' if above_r else 'NOT all'} (re-cut). "
             "**Recommend fixed membership** for stratum W: 121 pairs tie at key 0 and the full-data "
             "cut breaks ties by agent id (s1 has no a4 pair), while re-cut resamples re-break them "
             "at random, so re-cut s1/s2 intervals are off-centre (bootstrap mean v4 s1 "
             f"{f2(sc[0]['measured_boot_mean_recut'])} vs point {f2(sc[0]['measured'])}, v5 "
             f"{f2(R['strata_ci'][v5][0]['measured_boot_mean_recut'])} vs "
             f"{f2(R['strata_ci'][v5][0]['measured'])}) and wider. Keep re-cut for slopes "
             "(tie order moves them < 0.03). (c) and M3 below.")
    L.append("")
    m3 = R["M3_loao_x"]
    L.append("**M3 -- slope x = own p (stored) vs x = stratum mean LOAO key.** Re-cut CIs; "
             "last column CI of measured - predicted (LOAO x).")
    L.append("")
    L.append("| check | own p: measured / predicted | LOAO key: measured / predicted | diff |")
    L.append("|---|---|---|---|")
    for v in names:
        st_ = R["stored_slope_cis"][v]
        e = m3[v]["loao_key"]
        L.append(f"| {sh[v]} | {f2(st_['measured']['slope'])} {fci(st_['measured']['ci'])} / "
                 f"{f2(st_['predicted']['slope'])} {fci(st_['predicted']['ci'])} | "
                 f"{f2(e['measured']['slope'])} {fci(e['measured']['ci_recut'])} / "
                 f"{f2(e['predicted']['slope'])} {fci(e['predicted']['ci_recut'])} | "
                 f"{fci(e['measured_minus_predicted']['ci_recut'])} |")
    L.append("")
    lo_ = 100 * (1 - max(m3[v]["ratio_loao_over_own_p_measured_slope"] for v in names))
    hi_ = 100 * (1 - min(m3[v]["ratio_loao_over_own_p_measured_slope"] for v in names))
    L.append(f"Own success regresses to the mean relative to the sorting key (x range "
             f"{fci(m3[v4]['x_range_own_p'])} own vs {fci(m3[v4]['x_range_loao_key'])} key), so "
             f"LOAO-x slopes are {lo_:.0f}-{hi_:.0f}% shallower, measured and predicted alike. "
             "**Verdict: regressivity "
             + ("survives** for all five checks (CIs < 0; measured - predicted CI contains 0)."
                if R["M3_decision"]["all_checks_survive"] else
                "fails** for " + ", ".join(sh[v] for v in names if not m3[v]["survives"]) + "."))
    L.append("")
    L.append("**M5 -- pooled over 404 pairs.** measured [CI] / predicted [CI]; 1 - precision "
             "[CI] at K = 10 (K = 3, 5 values in result.json).")
    L.append("")
    L.append("| check | K=3 | K=5 | K=10 | 1-prec K=10 |")
    L.append("|---|---|---|---|---|")
    for v in names:
        cells = []
        for k in ("K3", "K5", "K10"):
            d = R["M5_pooled"][k][v]
            cells.append(f"{f2(d['measured'])} {fci(d['measured_ci'])} / {f2(d['predicted'])} "
                         f"{fci(d['predicted_ci'])}")
        d = R["M5_pooled"]["K10"][v]
        cells.append(f"{f2(d['one_minus_precision'])} {fci(d['one_minus_precision_ci'])}")
        L.append(f"| {sh[v]} | " + " | ".join(cells) + " |")
    L.append("")
    parts = []
    for tag, d in R["robustness_logs"].items():
        if "error" in d:
            parts.append(f"{tag}: ERROR {d['error']}")
            continue
        parts.append(f"{tag} (n={d['n_pairs']}): v4 "
                     + "/".join(f2(s_["measured"]) for s_ in d["checks"][v4]["strata"])
                     + f" (slope {f2(d['checks'][v4]['slope_measured'])}), v1 "
                     + "/".join(f2(s_["measured"]) for s_ in d["checks"][v1]["strata"]))
    L.append("**Robustness (measured W, s1..s5).** " + "; ".join(parts) + ".")
    L.append("")
    ts = R["tie_sensitivity"]["per_check"][v4]
    same = min(R["check_overlap"]["v1_vs_v2"]["share_pairs_same_stopping_time_by_stratum"][2:])
    L.append("**Caveats.** (i) Tie order: with random tie-breaking v4 s1 = "
             f"{f2(ts['s1']['mean'])} (range {f2(ts['s1']['min'])}-{f2(ts['s1']['max'])}), slope "
             f"{f2(ts['slope']['min'])} to {f2(ts['slope']['max'])}; v5's s1 < s2 is a tie-order "
             "artefact. (ii) ~81 pairs per stratum from 30 repositories: middle-stratum CIs span "
             "~0.3; hardest-minus-easiest is the robust effect size. (iii) Predicted W uses all 10 "
             "attempts (e4b convention). (iv) v1, v2, v6 are near-duplicates (in s3-s5 v1 and v2 "
             f"stop at the same attempt on {100 * same:.0f}% of pairs); not independent evidence.")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
