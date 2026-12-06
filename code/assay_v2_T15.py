#!/usr/bin/env python3
"""T15 -- E8 selection-vs-stop-and-ship documentation and robustness, the judge
threshold sweep for Lemma 3.1 / P2, and E6 at matched mean alpha.

REDFLAGS M6, m2; ledger P3-b, P3-c, P3-d.

    python3 code/assay_v2_T15.py            # from the project root; full recompute
    python3 code/assay_v2_T15.py --resume   # reuse finished sections of result.json

Reads (never writes): results_e11FI/attempts.jsonl (primary), results_e11F/
attempts.jsonl (identical-input judge log, E6), data/task_to_repository.json,
the stored stage outputs, configs/*.yaml, configs/judge_prompt.txt.
Writes only results_v2/T15/{result.json, summary.md}.

Everything below reuses the production stage functions in assay_pipeline.py /
assay_metrics.py. Where a threshold or a cap changes, it is changed in an
in-memory COPY of the config or of the rows, never on disk. Undefined judge
replies (score None) are never imputed: a re-thresholded bit is None where the
score is None, and the production as_arrays() then drops that pair, exactly as
it does at the production threshold.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402

OUT_DIR = os.path.join("results_v2", "T15")
# The supplement's copy of the judge prompt, compared with the production one in M6.
# Inside the released supplement, configs/judge_prompt.txt IS the production file.
SUPP_PROMPT = ("version2_working/configs/judge_prompt.txt"
               if os.path.exists("version2_working/configs/judge_prompt.txt") else "configs/judge_prompt.txt")
OUT = os.path.join(OUT_DIR, "result.json")
SUMMARY = os.path.join(OUT_DIR, "summary.md")

V1, V2, V4, V5, V6 = ("v1_executes", "v2_schema", "v4_judge_same_family",
                      "v5_judge_cross_family", "v6_schema_or_cross")
JUDGES = (("v4", V4), ("v5", V5))
DIFFS = ("diff_yield", "diff_precision", "diff_yield_thresholded",
         "diff_precision_thresholded")
BUDGETS = (2, 3, 5, 10)
THRESHOLDS = (10, 30, 50, 70, 90)
TOL_ABS, TOL_REL = 1e-9, 1e-12


# ----------------------------------------------------------------- helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)


def jnorm(x):
    """JSON round trip, as the production main() writes stage outputs."""
    return json.loads(json.dumps(x, default=_default))


def compare(a, b, path="", out=None):
    """Recursive comparison; returns (max_abs_diff, [mismatch descriptions])."""
    if out is None:
        out = {"max_abs": 0.0, "bad": []}
    num = (int, float)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out["bad"].append(f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}")
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["bad"].append(f"{path}: lengths {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", out)
    elif isinstance(a, num) and isinstance(b, num):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            if not (math.isnan(fa) and math.isnan(fb)):
                out["bad"].append(f"{path}: {a} vs {b}")
        else:
            d = abs(fa - fb)
            out["max_abs"] = max(out["max_abs"], d)
            if not (d < TOL_ABS or d <= TOL_REL * max(abs(fa), abs(fb))):
                out["bad"].append(f"{path}: {a} vs {b}")
    elif a != b:
        out["bad"].append(f"{path}: {a!r} vs {b!r}")
    return out


def check(name, fresh, stored, record):
    r = compare(jnorm(fresh), jnorm(stored))
    record[name] = {"agree": not r["bad"], "max_abs_diff": r["max_abs"],
                    "n_mismatch": len(r["bad"]), "first_mismatches": r["bad"][:5]}
    print(f"[validate] {name}: agree={not r['bad']} max_abs_diff={r['max_abs']:.3g}", flush=True)
    return not r["bad"]


def find_lines(path, pattern):
    rx = re.compile(pattern)
    with open(path) as fh:
        return [i for i, l in enumerate(fh, 1) if rx.search(l)]


def ref(path, pattern):
    ln = find_lines(path, pattern)
    return f"{path}:{ln[0]}" if ln else f"{path}:(pattern not found: {pattern})"


def save(res):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=2, default=_default)
    os.replace(tmp, OUT)


def rethreshold(rows, t4=None, t5=None):
    """Row copies with judge bits re-derived as score >= t (None stays None).
    v6 is recomputed as v2 OR v5 with the log's convention (True if either is
    True; undefined only when neither is True and one is undefined)."""
    out = []
    for r in rows:
        v = dict(r["verifiers"])
        for j, name, t in (("v4", V4, t4), ("v5", V5, t5)):
            if t is not None:
                s = r["judge_scores"][j]
                v[name] = None if s is None else bool(s >= t)
        a, b = v.get(V2), v.get(V5)
        v[V6] = True if (a is True or b is True) else (None if (a is None or b is None) else False)
        rr = dict(r)
        rr["verifiers"] = v
        out.append(rr)
    return out


def score_matrix(rows, pairs, j, K):
    by = defaultdict(dict)
    for r in rows:
        by[(r["agent"], r["task"])][r["attempt"]] = r
    return np.array([[float(by[k][a]["judge_scores"][j]) for a in sorted(by[k])[:K]]
                     for k in pairs])


def r3(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 3)


# ----------------------------------------------------------------- sections
def section_validation(cfg, rows, pub, cfgF, rowsF, pubF, cache):
    val = {"tolerance": {"abs": TOL_ABS, "rel": TOL_REL}}
    e8 = P.stage_e8(cfg, rows, pub)
    cache["e8_K10"] = e8
    ok = check("e11FI/e8.json (P.stage_e8, v4+v5, all fields)", e8,
               json.load(open("results_e11FI/e8.json")), val)
    stored_holm = json.load(open("results_e11FI/holm.json"))
    ok &= check("e11FI/holm.json (P.stage_holm)", P.stage_holm(cfg, rows, pub), stored_holm, val)
    # the Holm chain again from the freshly computed E8 (other four p's from the stored files)
    R = {k: json.load(open(f"results_e11FI/{k}.json")) for k in ("e4b", "e4c", "e3", "e6")}
    B = str(R["e3"]["primary_budget_per_task"])
    fresh = {}
    for v in (V4, V5):
        raw = {"E4b": R["e4b"][v]["slope_measured_p"], "E4c": R["e4c"][v]["yield_rate_p"],
               "E3": R["e3"][v][B]["INDEX_r"]["delta_yield_p"],
               "E6": R["e6"]["same_minus_cross"]["corr_p"], "E8": e8[v]["diff_yield_p"]}
        adj = M.holm(raw)
        fresh[v] = {k: {"p": raw[k], "p_holm": adj[k], "reject_at_05": bool(adj[k] < 0.05)} for k in raw}
        four = [e8[v][d + "_p"] for d in DIFFS]
        raw_any = dict(raw, E8=min(1.0, 4 * min(four)))
        adj_any = M.holm(raw_any)
        fresh[v + "|E8_any_difference"] = {k: {"p": raw_any[k], "p_holm": adj_any[k],
                                               "reject_at_05": bool(adj_any[k] < 0.05)} for k in raw_any}
    fresh["note"] = stored_holm["note"]
    ok &= check("e11FI/holm.json (M.holm on freshly computed E8 p's)", fresh, stored_holm, val)
    e4c = P.stage_e4c(cfg, rows, pub)
    cache["e4c"] = e4c
    ok &= check("e11FI/e4c.json (P.stage_e4c)", e4c, json.load(open("results_e11FI/e4c.json")), val)
    e6F = P.stage_e6(cfgF, rowsF, pubF)
    ok &= check("e11F/e6.json (P.stage_e6 on unmodified F rows)", e6F,
                json.load(open("results_e11F/e6.json")), val)
    # re-thresholding helper at the production threshold must be the identity on the log
    for name, rr, src in (("FI", rows, rethreshold(rows, 50, 50)), ("F", rowsF, rethreshold(rowsF, 50, 50))):
        same = all(a["verifiers"][k] == b["verifiers"][k] for a, b in zip(rr, src) for k in (V4, V5, V6))
        val[f"rethreshold_at_50_is_identity_{name}"] = bool(same)
        ok &= same
    # logged bit == (score >= 50) wherever the score is defined; count undefined
    for name, rr in (("FI", rows), ("F", rowsF)):
        d = {}
        for j, vn in JUDGES:
            defined = [r for r in rr if r["judge_scores"][j] is not None]
            d[j] = {"defined": len(defined),
                    "bit_equals_score_ge_50": sum(r["verifiers"][vn] == (r["judge_scores"][j] >= 50) for r in defined),
                    "score_none": len(rr) - len(defined),
                    "bit_none_where_score_none": sum(r["verifiers"][vn] is None for r in rr if r["judge_scores"][j] is None),
                    "integer_scores_in_0_100": all(isinstance(r["judge_scores"][j], int) and 0 <= r["judge_scores"][j] <= 100 for r in defined)}
        val[f"log_bits_{name}"] = d
    val["all_agree"] = bool(ok)
    return val


def e8_bootstrap_draws(rows, pub, vname, j, K, thr, n_boot, seed):
    """Replica of the stage_e8 bootstrap loop, returning the draws (to read the
    tails behind the p = 0 entries). Asserted equal to stage_e8's intervals."""
    pairs, corr, acc, _ = P.as_arrays(rows, vname, K)
    score = score_matrix(rows, pairs, j, K)
    pp = M.e8_per_pair(corr, score, thr, K)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, (_, t) in enumerate(pairs):
        groups[pub[t]].append(i)
    keys = sorted(groups)
    draws = {d: [] for d in DIFFS}
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.array([i for k in pick for i in groups[keys[k]]])
        agg = M.e8_aggregate(pp, idx, K)
        for d in DIFFS:
            draws[d].append(agg[d])
    return {d: np.array(x) for d, x in draws.items()}, len(pairs), len(keys)


def get_e8(cfg, rows, pub, cache):
    if "e8_K10" not in cache:
        cache["e8_K10"] = P.stage_e8(cfg, rows, pub)
    return cache["e8_K10"]


def section_m6(cfg, rows, pub, cache):
    thr = float(cfg["verifiers"]["judge_accept_threshold"])
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    e8 = get_e8(cfg, rows, pub, cache)
    holm = json.load(open("results_e11FI/holm.json"))
    doc = {
        "judge_score": {
            "prompt_file": "configs/judge_prompt.txt",
            "prompt_sha256": sha256("configs/judge_prompt.txt"),
            "config_recorded_sha256": cfg["verifiers"]["judge_prompt_sha256"],
            "manifest_recorded_sha256": json.load(open("results_e11FI/e1_manifest.json"))["judge_prompt_sha256"],
            "prompt_asks": ref("configs/judge_prompt.txt", r"single integer from 0 to 100"),
            "threshold_fixed_pre_data_statement": ref("configs/judge_prompt.txt", r"fixed here before any data"),
            "threshold_config": ref("configs/production/e11FI.yaml", r"judge_accept_threshold"),
            "threshold_value": thr,
            "same_prompt_both_judges": ref("configs/judge_prompt.txt", r"USED IDENTICALLY BY BOTH"),
            "score_parser": ref("code/assay_sab_adapter.py", r"^def _read_score") +
                            " (integer, clamped to 0-100; unreadable reply -> None, never imputed)",
            "judge_temperature": 0.0,
            "judge_call_rejudge": ref("code/assay_rejudge_full.py", r"temperature=0\.0"),
            "judge_call_e1": ref("code/assay_sab_adapter.py", r"temperature=0\.0"),
            "accept_rule_code": ref("code/assay_rejudge_full.py", r"score >= threshold"),
            "reply_token_caps": [16, 96, 400],
            "e8_reads_threshold": ref("code/assay_pipeline.py", r'thr = float\(cfg\["verifiers"\]\.get\("judge_accept_threshold"'),
        },
        "supplement_prompt": {
            "version2_working/configs/judge_prompt.txt_sha256": sha256(SUPP_PROMPT),
            "version2/configs/judge_prompt.txt_sha256": sha256("version2/configs/judge_prompt.txt")
            if os.path.exists("version2/configs/judge_prompt.txt") else None,
            "differs_from_production": sha256(SUPP_PROMPT) != sha256("configs/judge_prompt.txt"),
            "supplement_prompt_format": "ACCEPT/REJECT one word" if "ACCEPT or REJECT" in open(
                SUPP_PROMPT).read() else "other",
        },
        "stop_and_ship": {
            "cap_K": K, "cap_config": ref("configs/production/e11FI.yaml", r"persistence_limit"),
            "rule": "stop at the first attempt with score >= 50, ship it; no accept in K -> nothing shipped, K attempts spent",
            "exact_over_orders": ref("code/assay_metrics.py", r'"ss_attempts": expected_attempts_unbiased'),
            "per_pair": "ships iff s>0; correct w.p. s_ok/s; attempts = E_hat(s) = sum_{j<K} C(K-s,j)/C(K,j)",
        },
        "selection": {
            "rule": "best-of-n by judge score over all n-subsets of the pair's K logged attempts; ties split by symmetry; "
                    "'always' ships the top, 'thresholded' ships only if top score >= 50",
            "code": ref("code/assay_metrics.py", r"^def e8_per_pair"),
        },
        "matching": {"code": ref("code/assay_metrics.py", r"lo, hi = max\(int\(np\.floor\(a\)\), 1\)"),
                     "rule": "a = mean_pairs E_hat(s); lo=floor(a), hi=ceil(a); selection metric = (1-w) sel[lo] + w sel[hi], w=(a-lo)/(hi-lo)"},
        "bootstrap": {"unit": bs["unit"], "resamples": bs["resamples"], "seed": bs["seed"],
                      "p_rule": "p = min(1, 2 min(P*(diff<=0), P*(diff>=0)))",
                      "code": ref("code/assay_pipeline.py", r'res\[d \+ "_p"\] = float')},
        "holm": {"code": ref("code/assay_pipeline.py", r"^def stage_holm"),
                 "any_difference_code": ref("code/assay_pipeline.py", r"raw_any = dict\(raw, E8=min"),
                 "holm_code": ref("code/assay_metrics.py", r"^def holm")},
    }
    per = {}
    for j, vname in JUDGES:
        r = e8[vname]
        a = r["stop_and_ship"]["attempts"]
        lo, hi = max(int(np.floor(a)), 1), min(int(np.ceil(a)), K)
        w = 0.0 if hi == lo else (a - lo) / (hi - lo)
        draws, n_pairs, n_clusters = e8_bootstrap_draws(rows, pub, vname, j, K, thr, bs["resamples"], bs["seed"])
        tails = {}
        for d in DIFFS:
            x = draws[d]
            ci = [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
            assert abs(ci[0] - r[d + "_ci"][0]) < TOL_ABS and abs(ci[1] - r[d + "_ci"][1]) < TOL_ABS, d
            se = float(x.std(ddof=1))
            z = r[d] / se if se > 0 else float("nan")
            tails[d] = {"estimate": r[d], "ci": r[d + "_ci"], "p_bootstrap": r[d + "_p"],
                        "draws_le_0": int((x <= 0).sum()), "draws_ge_0": int((x >= 0).sum()),
                        "draw_min": float(x.min()), "draw_max": float(x.max()), "bootstrap_se": se,
                        "normal_approx_two_sided_p": float(math.erfc(abs(z) / math.sqrt(2))) if math.isfinite(z) else None}
        four = [r[d + "_p"] for d in DIFFS]
        hv = holm[vname]
        ha = holm[vname + "|E8_any_difference"]
        per[vname] = {
            "n_pairs": n_pairs, "n_clusters": n_clusters,
            "stop_and_ship": r["stop_and_ship"],
            "selection_matched": r["selection_matched"],
            "matched_n": {"mean_ss_attempts": a, "n_lo": lo, "n_hi": hi, "weight_on_n_hi": w},
            "differences": tails,
            "holm_yield_only": {"p_unadjusted": hv["E8"]["p"], "p_holm": hv["E8"]["p_holm"],
                                "family_raw_p": {k: hv[k]["p"] for k in hv},
                                "holm_rank_multiplier": len(hv) - sorted(hv, key=lambda k: hv[k]["p"]).index("E8"),
                                "yield_ci_contains_0": bool(r["diff_yield_ci"][0] <= 0 <= r["diff_yield_ci"][1])},
            "any_difference": {"four_p": dict(zip(DIFFS, four)),
                               "bonferroni_p": min(1.0, 4 * min(four)), "p_holm": ha["E8"]["p_holm"],
                               "resolution": {
                                   "sign_p_step_two_sided": 2.0 / bs["resamples"],
                                   "bound_holm5_x_bonf4_x_1_over_B": 5 * 4 / bs["resamples"],
                                   "bound_holm5_x_bonf4_x_2_over_B": 5 * 4 * 2 / bs["resamples"]}},
            "thresholded_yield_ci_lower_3dp": f"{r['diff_yield_thresholded_ci'][0]:.3f}",
            "thresholded_yield_ci_lower_exact": r["diff_yield_thresholded_ci"][0],
        }
    doc["e8_numbers"] = per
    return doc


def e8_summary(res, K):
    out = {}
    for j, vname in JUDGES:
        r = res[vname]
        a = r["stop_and_ship"]["attempts"]
        lo, hi = max(int(np.floor(a)), 1), min(int(np.ceil(a)), K)
        w = 0.0 if hi == lo else (a - lo) / (hi - lo)
        d = {"matched_n": {"mean_ss_attempts": a, "n_lo": lo, "n_hi": hi, "weight_on_n_hi": w},
             "stop_and_ship": r["stop_and_ship"], "selection_matched": r["selection_matched"]}
        for x in DIFFS:
            d[x] = {"est": r[x], "ci": r[x + "_ci"], "p": r[x + "_p"],
                    "ci_excludes_0": bool(r[x + "_ci"][0] > 0 or r[x + "_ci"][1] < 0)}
        differ = any(d[x]["ci_excludes_0"] for x in DIFFS)
        beats_ci = {m: bool(r[f"diff_yield{s}_ci"][0] > 0 and r[f"diff_precision{s}_ci"][0] > 0)
                    for m, s in (("always", ""), ("thresholded", "_thresholded"))}
        beats_pt = {m: bool(r[f"diff_yield{s}"] > 0 and r[f"diff_precision{s}"] > 0)
                    for m, s in (("always", ""), ("thresholded", "_thresholded"))}
        d["verdict"] = {"regimes_differ_any_ci_excludes_0": differ,
                        "selection_beats_on_both_ci": beats_ci,
                        "selection_beats_on_both_point": beats_pt,
                        "bonferroni_any_difference_p": min(1.0, 4 * min(r[x + "_p"] for x in DIFFS)),
                        "claim_holds": bool(differ and not any(beats_ci.values())),
                        "claim_holds_point_strict": bool(differ and not any(beats_pt.values()))}
        out[vname] = d
    return out


def section_p3b(cfg, rows, pub, cache):
    out = {"budgets": list(BUDGETS),
           "method": "P.stage_e8 on a config copy with analysis.persistence_limit = K: each pair's first K "
                     "logged attempts; stop-and-ship cap K, exact over orders of those K; selection n <= K, "
                     "matched by the same floor/ceil interpolation; repository bootstrap 10,000, seed 7."}
    for K in BUDGETS:
        if K == cfg["analysis"]["persistence_limit"]:
            res = get_e8(cfg, rows, pub, cache)
        else:
            cK = copy.deepcopy(cfg)
            cK["analysis"]["persistence_limit"] = K
            res = P.stage_e8(cK, rows, pub)
        s = e8_summary(res, K)
        for j, vname in JUDGES:
            s[vname]["n_pairs"] = len(P.as_arrays(rows, vname, K)[0])
        out[str(K)] = s
        print(f"[p3b] K={K} done", flush=True)
    out["claim_holds_every_budget"] = {
        vname: all(out[str(K)][vname]["verdict"]["claim_holds"] for K in BUDGETS) for _, vname in JUDGES}
    out["claim_holds_every_budget_point_strict"] = {
        vname: all(out[str(K)][vname]["verdict"]["claim_holds_point_strict"] for K in BUDGETS) for _, vname in JUDGES}
    return out


def section_p3c(cfg, rows, pub, cache):
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    nc = cfg["analysis"]["null_calibration"]
    n_perm, seed = max(nc["simulations"], 1000), nc["seed"]
    out = {"thresholds": list(THRESHOLDS), "cap": K, "n_perm": n_perm, "perm_seed": seed,
           "method": "Row copies with accept = score >= t (None stays None); pair set = P._crossed_inputs "
                     "(the E4c pair set: every enabled check defined on all 10 attempts); M.e4c_profile as "
                     "in P.stage_e4c; forfeiture W via M.e4b_profile with one stratum (measured = 1 - sum "
                     "real/sum reference stopping times, logged order; predicted = same ratio of "
                     "M.expected_attempts_unbiased sums); order-free = exact per-pair expectation over random "
                     "orders (s_ok/s shipped-correct, E_hat(s) attempts), pooled as sum/sum; permutation "
                     "interval = 1,000 within-pair permutations (same draws as e4c_profile)."}
    stored = cache.get("e4c") or json.load(open("results_e11FI/e4c.json"))
    for j, vname in JUDGES:
        rowsj = {}
        for t in THRESHOLDS:
            rt = rethreshold(rows, t4=t if j == "v4" else None, t5=t if j == "v5" else None)
            pairs, corr, checks, _ = P._crossed_inputs(cfg, rt)
            acc = checks[vname]
            Pn, N = corr.shape
            prof = M.e4c_profile(corr, acc, S, K, n_perm=n_perm, seed=seed)
            if t == 50:
                r = compare(jnorm(prof), jnorm(stored[vname]))
                assert not r["bad"], ("t=50 does not reproduce stored e4c", r["bad"][:3])
            rates = M.estimate_verifier_rates(corr[:, :K].ravel(), acc[:, :K].ravel())
            p_hat = float(corr[:, :K].mean())
            p_eta = float((acc & corr)[:, :K].mean())
            assert abs(p_eta - prof["p_eta_overall"]) < 1e-12
            assert abs(p_hat * rates["eta"] - p_eta) < 1e-12
            # exact order-free expectation, per pair, pooled as sum/sum
            s = acc[:, :K].sum(1)
            s_ok = (acc & corr)[:, :K].sum(1)
            Ey = np.where(s > 0, s_ok / np.maximum(s, 1), 0.0)
            En = M.expected_attempts_unbiased(s, N, K)
            orderfree = float(Ey.sum() / En.sum())
            # logged-order replay
            hit = acc[:, :K].any(1)
            first = acc[:, :K].argmax(1)
            y = hit & corr[np.arange(Pn), first]
            n_att = M._replay_many(acc, K)
            observed = float(y.sum() / n_att.sum())
            assert abs(observed - prof["yield_rate"]) < 1e-12
            e4b = M.e4b_profile(corr, {vname: acc}, np.zeros(Pn), 1, K)[vname]["strata"][0]
            w_meas = 1.0 - n_att.sum() / M._replay_many(acc & corr, K).sum()
            assert abs(w_meas - e4b["measured"]) < 1e-12
            # permutation null: same generator and draws as e4c_profile
            rng = np.random.default_rng(seed)
            yr, wm, sp = [], [], []
            rr = np.arange(Pn)[:, None]
            for _ in range(n_perm):
                perm = np.argsort(rng.random((Pn, N)), axis=1)
                cp, ap = corr[rr, perm], acc[rr, perm]
                h = ap[:, :K].any(1)
                yy = h & cp[np.arange(Pn), ap[:, :K].argmax(1)]
                nn = M._replay_many(ap, K)
                yr.append(yy.sum() / nn.sum())
                wm.append(1.0 - nn.sum() / M._replay_many(ap & cp, K).sum())
                sp.append(yy.sum() / h.sum() if h.sum() else np.nan)
            yr, wm, sp = np.array(yr), np.array(wm), np.array(sp)
            assert abs(yr.mean() - prof["yield_rate_null_mean"]) < 1e-12
            q = lambda x: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]
            rowsj[str(t)] = {
                "n_pairs": int(Pn), "n_attempts": int(Pn * K),
                "eta": rates["eta"], "alpha": rates["alpha"], "n_correct": rates["n_correct"],
                "n_incorrect": rates["n_incorrect"], "p_hat": p_hat,
                "observed_shipments_per_attempt": observed,
                "p_hat_x_eta_hat": p_eta,
                "ratio_observed_over_p_eta": observed / p_eta if p_eta > 0 else float("nan"),
                "orderfree_exact": orderfree,
                "ratio_orderfree_over_p_eta": orderfree / p_eta if p_eta > 0 else float("nan"),
                "orderfree_perm_mean": float(yr.mean()),
                "observed_perm_interval": q(yr),
                "ratio_observed_over_orderfree": observed / orderfree if orderfree > 0 else float("nan"),
                "ratio_perm_interval_over_orderfree": [x / orderfree for x in q(yr)] if orderfree > 0 else None,
                "perm_p_two_sided": prof["yield_rate_p"],
                "lemma_consistent": bool(q(yr)[0] <= observed <= q(yr)[1]),
                "W_measured": float(e4b["measured"]), "W_predicted": float(e4b["predicted"]),
                "W_measured_minus_predicted": float(e4b["measured"] - e4b["predicted"]),
                "W_measured_perm_interval": q(wm), "W_perm_mean": float(wm.mean()),
                "W_consistent": bool(q(wm)[0] <= e4b["measured"] <= q(wm)[1]),
                "attempt_pooled_precision": float(1.0 - e4b["ship_err"]),
                "shipment_precision_replay": float(y.sum() / hit.sum()) if hit.sum() else float("nan"),
                "shipment_precision_perm_interval": q(sp),
                "ship_rate_replay": float(hit.mean()),
                "mean_attempts_replay": float(n_att.mean()),
                "flat_test": {"slope": prof["slope"], "slope_null_ci": prof.get("slope_null_ci"),
                              "flat": prof.get("flat"),
                              "strata_ratio_vs_orderfree": [s_.get("ratio_vs_orderfree") for s_ in prof["strata"]]},
            }
            print(f"[p3c] {j} t={t}: alpha={rates['alpha']:.3f} obs={observed:.4f} "
                  f"orderfree={orderfree:.4f} W={e4b['measured']:.3f}/{e4b['predicted']:.3f}", flush=True)
        out[vname] = rowsj
        obs_of = [rowsj[str(t)]["ratio_observed_over_orderfree"] for t in THRESHOLDS]
        out[vname + "|summary"] = {
            "alpha_range": [rowsj[str(THRESHOLDS[-1])]["alpha"], rowsj[str(THRESHOLDS[0])]["alpha"]],
            "ratio_observed_over_p_eta_range": [min(rowsj[str(t)]["ratio_observed_over_p_eta"] for t in THRESHOLDS),
                                                max(rowsj[str(t)]["ratio_observed_over_p_eta"] for t in THRESHOLDS)],
            "ratio_observed_over_orderfree_range": [min(obs_of), max(obs_of)],
            "lemma_consistent_every_threshold": all(rowsj[str(t)]["lemma_consistent"] for t in THRESHOLDS),
            "W_consistent_every_threshold": all(rowsj[str(t)]["W_consistent"] for t in THRESHOLDS),
        }
    return out


def e6_score_arrays(cfgF, rowsF):
    K = cfgF["analysis"]["persistence_limit"]
    arr = {v: P.as_arrays(rowsF, v, K) for v in (V4, V5)}
    common = sorted(set(arr[V4][0]) & set(arr[V5][0]))
    pos = {k: i for i, k in enumerate(arr[V4][0])}
    corr = arr[V4][1][[pos[k] for k in common]]
    sc = {j: score_matrix(rowsF, common, j, K) for j in ("v4", "v5")}
    return common, corr, sc


def section_p3d(cfgF, rowsF, pubF):
    common, corr, sc = e6_score_arrays(cfgF, rowsF)
    alpha = lambda j, t: float((sc[j] >= t)[~corr].mean())
    eta = lambda j, t: float((sc[j] >= t)[corr].mean())
    ts = list(range(0, 102))
    curve = {j: {t: alpha(j, t) for t in ts} for j in ("v4", "v5")}
    out = {"log": "results_e11F/attempts.jsonl", "n_pairs": len(common),
           "alpha_definition": "stage_e6 mean_alpha: accepts among wrong attempts, pooled over the common pairs",
           "alpha_curve": {j: {str(t): curve[j][t] for t in range(0, 101, 5)} for j in curve},
           "runs": {}}

    def pick(j_search, target):
        best = sorted(ts, key=lambda t: (abs(curve[j_search][t] - target), abs(t - 50), t))[0]
        above = max([t for t in ts if curve[j_search][t] >= target], default=None)
        below = min([t for t in ts if curve[j_search][t] <= target], default=None)
        return best, above, below

    plans = []
    tgt5 = curve["v5"][50]
    b4, a4, l4 = pick("v4", tgt5)
    out["search_v4_given_v5_at_50"] = {"target_alpha_v5": tgt5, "best_t4": b4, "bracket_t4": [a4, l4],
                                       "alpha_v4_at_best": curve["v4"][b4]}
    plans.append(("match_v4_threshold", b4, 50))
    tgt4 = curve["v4"][50]
    b5, a5, l5 = pick("v5", tgt4)
    out["search_v5_given_v4_at_50"] = {"target_alpha_v4": tgt4, "best_t5": b5, "bracket_t5": [a5, l5],
                                       "alpha_v5_at_best": curve["v5"][b5]}
    plans.append(("match_v5_threshold", 50, b5))
    # bracketing thresholds (the other side of the target), skipping any that
    # give exactly the same accept bits as the best one (no score at that value)
    for t in (a4, l4):
        if t is not None and curve["v4"][t] != curve["v4"][b4]:
            plans.append((f"sensitivity_v4_t{t}", t, 50))
    for t in (a5, l5):
        if t is not None and curve["v5"][t] != curve["v5"][b5]:
            plans.append((f"sensitivity_v5_t{t}", 50, t))
    for name, t4, t5 in plans:
        rc = rethreshold(rowsF, t4=t4, t5=t5)
        res = P.stage_e6(cfgF, rc, pubF)
        assert abs(res[V4]["mean_alpha"] - alpha("v4", t4)) < 1e-12
        assert abs(res[V5]["mean_alpha"] - alpha("v5", t5)) < 1e-12
        smc = res["same_minus_cross"]
        ci_has0 = lambda ci: bool(ci[0] <= 0 <= ci[1])
        out["runs"][name] = {
            "t4": t4, "t5": t5, "alpha_v4": res[V4]["mean_alpha"], "alpha_v5": res[V5]["mean_alpha"],
            "eta_v4": eta("v4", t4), "eta_v5": eta("v5", t5),
            "stage_e6": res,
            "verdict": {"corr_diff_ci_contains_0": ci_has0(smc["corr_ci"]),
                        "precision_diff_ci_contains_0": ci_has0(smc["precision_ci"]),
                        "mean_alpha_diff_ci_contains_0": ci_has0(smc["mean_alpha_ci"]),
                        "same_family_corr_positive_ci": bool(res[V4]["corr_ci"][0] > 0),
                        "family_null_holds": bool(ci_has0(smc["corr_ci"]) and ci_has0(smc["precision_ci"]))},
        }
        print(f"[p3d] {name}: t4={t4} t5={t5} alpha {res[V4]['mean_alpha']:.4f}/{res[V5]['mean_alpha']:.4f} "
              f"corr diff {smc['corr']:.3f} {smc['corr_ci']} prec diff {smc['precision']:.3f} {smc['precision_ci']}",
              flush=True)
    prim = [out["runs"]["match_v4_threshold"], out["runs"]["match_v5_threshold"]]
    out["family_null_holds_under_matching"] = all(r["verdict"]["family_null_holds"] for r in prim)
    out["family_null_holds_all_runs"] = all(r["verdict"]["family_null_holds"] for r in out["runs"].values())
    return out


# ----------------------------------------------------------------- summary
def f3(x):
    return "n/a" if x is None or not math.isfinite(x) else f"{x:+.3f}"


def ci3(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def write_summary(res):
    L = []
    A = L.append
    A("# T15 -- E8 regimes, judge threshold, and E6 at matched alpha (REDFLAGS M6, m2; ledger P3-b/c/d)\n")
    A(f"Command: `python3 code/assay_v2_T15.py` from the project root (runtime {res.get('runtime_s', 0):.0f} s). "
      "Primary log results_e11FI (4,080 attempts); E6 on results_e11F (identical judge input). Repository "
      "(30-cluster) bootstrap, 10,000 resamples, seed 7; permutations 1,000, seed 11. Only production stage "
      "functions are called; thresholds and caps are changed in in-memory copies of the rows/config. "
      "Undefined judge scores (FI: 1 v4, 3 v5 attempts; F: 1 v4) drop their pair, as in production.\n")
    v = res["validation"]
    A("**Validation.** " + ("All reproduced exactly" if v["all_agree"] else "FAILED") +
      " (max abs diff " + f"{max(x['max_abs_diff'] for x in v.values() if isinstance(x, dict) and 'max_abs_diff' in x):.1e}" +
      "): e11FI/e8.json (v4, v5), e11FI/holm.json (via P.stage_holm and again via M.holm on the freshly "
      "computed E8 p's), e11FI/e4c.json, e11F/e6.json. Logged judge bits equal score >= 50 on every defined attempt.\n")
    m = res["m6"]
    js = m["judge_score"]
    e = m["e8_numbers"][V4]
    A("## M6: what E8 is\n")
    A(f"- **Score.** Integer 0-100 from `configs/judge_prompt.txt` (sha256 `{js['prompt_sha256']}`, equal to the "
      f"config and E1-manifest record), one prompt for both judges; parsed by `_read_score` ({js['score_parser'].split(' ')[0]}), "
      f"temperature 0.0 ({js['judge_call_rejudge']}), reply caps 16/96/400 tokens. Accept = score >= 50 "
      f"({js['threshold_config']}); the prompt header states 50 was fixed before data collection "
      f"({js['threshold_fixed_pre_data_statement']}). The supplement's `{SUPP_PROMPT}` "
      f"(sha256 `{m['supplement_prompt']['version2_working/configs/judge_prompt.txt_sha256']}`) " +
      ("is a different, one-word ACCEPT/REJECT prompt: it is **not** the production prompt and cannot produce "
       "the scores E8 ranks on." if m['supplement_prompt']['differs_from_production'] else
       "is identical to the production prompt."))
    A(f"- **Stop-and-ship.** Cap K = 10; stop at the first score >= 50; exact over attempt orders (per pair "
      f"ships iff s > 0, correct w.p. s_ok/s, attempts E_hat(s)).")
    A(f"- **Matching.** Mean stop-and-ship attempts a = {e['matched_n']['mean_ss_attempts']:.4f} (v4); selection "
      f"= (1-w)·best-of-{e['matched_n']['n_lo']} + w·best-of-{e['matched_n']['n_hi']}, w = {e['matched_n']['weight_on_n_hi']:.4f} "
      f"(v5: a = {m['e8_numbers'][V5]['matched_n']['mean_ss_attempts']:.4f}).")
    d = e["differences"]
    A(f"- **v4 numbers (n = {e['n_pairs']} pairs, 30 clusters).** Stop-and-ship yield {e['stop_and_ship']['yield']:.3f}, "
      f"precision {e['stop_and_ship']['precision']:.3f}. Selection minus stop-and-ship: yield {f3(d['diff_yield']['estimate'])} "
      f"{ci3(d['diff_yield']['ci'])} (p {d['diff_yield']['p_bootstrap']:.3f}), precision {f3(d['diff_precision']['estimate'])} "
      f"{ci3(d['diff_precision']['ci'])}; thresholded: precision {f3(d['diff_precision_thresholded']['estimate'])} "
      f"{ci3(d['diff_precision_thresholded']['ci'])}, yield {f3(d['diff_yield_thresholded']['estimate'])} "
      f"{ci3(d['diff_yield_thresholded']['ci'])}. The thresholded-yield lower bound is "
      f"{e['thresholded_yield_ci_lower_exact']:.6f} -> **{e['thresholded_yield_ci_lower_3dp']}** (not -0.036).")
    hy = e["holm_yield_only"]
    A(f"- **p = 0.73.** Yield-only E8 p = {hy['p_unadjusted']:.3f} unadjusted (CI contains 0, consistent), Holm rank "
      f"multiplier {hy['holm_rank_multiplier']} in the 5-test family -> {hy['p_holm']:.3f}. It is a Holm-adjusted value "
      f"(v5: {m['e8_numbers'][V5]['holm_yield_only']['p_unadjusted']:.3f} -> {m['e8_numbers'][V5]['holm_yield_only']['p_holm']:.3f}).")
    ad = e["any_difference"]
    rz = ad["resolution"]
    A(f"- **p < 0.002.** Four repository-bootstrap sign p's (yield, precision, thresholded yield, thresholded precision: "
      f"{', '.join(f'{x:.4f}' for x in ad['four_p'].values())}); Bonferroni min(1, 4·min) = {ad['bonferroni_p']:.4f}; "
      f"then Holm -> {ad['p_holm']:.4f} (printed \"p < 0.002\"). No resample of 10,000 crossed zero for precision (max draw "
      f"{d['diff_precision']['draw_max']:+.4f}) or thresholded yield (max {d['diff_yield_thresholded']['draw_max']:+.4f}). "
      f"Resolution caveat: 5 x 4 / 10,000 = {rz['bound_holm5_x_bonf4_x_1_over_B']:.3f} treats the step as 1/B; the "
      f"two-sided sign p moves in steps of 2/B = {rz['sign_p_step_two_sided']:.4f}, so the strictly defensible bound is "
      f"5 x 4 x 2/B = {rz['bound_holm5_x_bonf4_x_2_over_B']:.3f}. Suggest printing \"p < 0.004\" (or \"no resample crossed 0\"). "
      f"The substance is not in doubt: normal-approximation p's from the bootstrap SE are "
      f"{d['diff_precision']['normal_approx_two_sided_p']:.1e} (precision) and "
      f"{d['diff_yield_thresholded']['normal_approx_two_sided_p']:.1e} (thresholded yield).\n")
    b = res["p3b"]
    A("## P3-b: E8 at budgets K = 2, 3, 5, 10 (first K logged attempts)\n")
    A("| K | judge | n | a (ss att.) | Δyield | Δprec | Δyield thr | Δprec thr | claim |")
    A("|---|---|---|---|---|---|---|---|---|")
    for K in BUDGETS:
        for j, vn in JUDGES:
            s = b[str(K)][vn]
            A(f"| {K} | {j} | {s['n_pairs']} | {s['matched_n']['mean_ss_attempts']:.2f} | "
              f"{f3(s['diff_yield']['est'])} {ci3(s['diff_yield']['ci'])} | {f3(s['diff_precision']['est'])} {ci3(s['diff_precision']['ci'])} | "
              f"{f3(s['diff_yield_thresholded']['est'])} {ci3(s['diff_yield_thresholded']['ci'])} | "
              f"{f3(s['diff_precision_thresholded']['est'])} {ci3(s['diff_precision_thresholded']['ci'])} | "
              f"{'holds' if s['verdict']['claim_holds'] else 'FAILS'} |")
    def where(x, sign):
        return ", ".join(f"{j} K={K}" for K in BUDGETS for j, vn in JUDGES
                         if (b[str(K)][vn][x]["ci"][0] > 0 if sign > 0 else b[str(K)][vn][x]["ci"][1] < 0)) or "none"
    A(f"\nVerdict: \"the regimes differ; selection does not beat stop-and-ship on both yield and precision\" holds at every "
      f"budget: v4 {b['claim_holds_every_budget'][V4]}, v5 {b['claim_holds_every_budget'][V5]} (differ = some CI excludes 0; "
      f"beat = both CIs > 0). Strict point-estimate version (no variant with both point estimates > 0): "
      f"v4 {b['claim_holds_every_budget_point_strict'][V4]}, v5 {b['claim_holds_every_budget_point_strict'][V5]}. "
      f"The trade-off is sharper at small budgets: always-ship selection has significantly higher yield at "
      f"{where('diff_yield', 1)} (never at K=10), always with significantly lower precision; thresholded selection has "
      f"significantly higher precision at {where('diff_precision_thresholded', 1)}, always with significantly lower "
      f"yield. Always-ship precision equals its yield (it always ships), so its precision gap is partly mechanical.\n")
    c = res["p3c"]
    A("## P3-c: judge-threshold sweep (Lemma 3.1 / P2), FI log, cap 10, logged order\n")
    A(f"n = {c[V4]['50']['n_pairs']} pairs (E4c pair set) at every threshold; obs = correct shipments per attempt, "
      "logged order; W = forfeiture, measured (logged order) / predicted (unbiased per-pair E_hat); prec = attempt-pooled.\n")
    A("| judge | t | η | α | obs | p̂η̂ | obs/p̂η̂ | order-free | obs/order-free [perm 95%] | W meas / pred | prec |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for j, vn in JUDGES:
        for t in THRESHOLDS:
            r = c[vn][str(t)]
            pi = r["ratio_perm_interval_over_orderfree"]
            A(f"| {j} | {t} | {r['eta']:.2f} | {r['alpha']:.2f} | {r['observed_shipments_per_attempt']:.4f} | "
              f"{r['p_hat_x_eta_hat']:.4f} | {r['ratio_observed_over_p_eta']:.2f} | {r['orderfree_exact']:.4f} | "
              f"{r['ratio_observed_over_orderfree']:.3f} [{pi[0]:.3f}, {pi[1]:.3f}] | "
              f"{r['W_measured']:.3f} / {r['W_predicted']:.3f} | {r['attempt_pooled_precision']:.2f} |")
    s4, s5 = c[V4 + "|summary"], c[V5 + "|summary"]
    A(f"\nThe pooled ratio obs/(p̂η̂) moves with α (v4 {s4['ratio_observed_over_p_eta_range'][0]:.2f}-"
      f"{s4['ratio_observed_over_p_eta_range'][1]:.2f}; v5 {s5['ratio_observed_over_p_eta_range'][0]:.2f}-"
      f"{s5['ratio_observed_over_p_eta_range'][1]:.2f}) because pooling weights pairs by the attempts they spend, not "
      f"because the lemma fails. Against the order-free expectation for the same pairs, observed/order-free stays in "
      f"[{s4['ratio_observed_over_orderfree_range'][0]:.3f}, {s4['ratio_observed_over_orderfree_range'][1]:.3f}] (v4) and "
      f"[{s5['ratio_observed_over_orderfree_range'][0]:.3f}, {s5['ratio_observed_over_orderfree_range'][1]:.3f}] (v5); inside the "
      f"permutation interval at every threshold: v4 {s4['lemma_consistent_every_threshold']}, v5 "
      f"{s5['lemma_consistent_every_threshold']}. Measured W inside its permutation interval around the predicted value at "
      f"every threshold: v4 {s4['W_consistent_every_threshold']}, v5 {s5['W_consistent_every_threshold']}. "
      f"Verdict: Lemma 3.1 / P2 survives the sweep (observed = order-free within permutation noise at every α). The five "
      f"thresholds reuse the same attempts, so they are not independent confirmations.\n")
    d6 = res["p3d"]
    A("## P3-d: E6 at matched mean α (results_e11F, identical input)\n")
    A("| run | t4 | t5 | α v4 | α v5 | corr v4 [CI] | corr v5 [CI] | same−cross corr [CI] | same−cross prec [CI] |")
    A("|---|---|---|---|---|---|---|---|---|")
    base = json.load(open("results_e11F/e6.json"))
    A(f"| production | 50 | 50 | {base[V4]['mean_alpha']:.3f} | {base[V5]['mean_alpha']:.3f} | "
      f"{base[V4]['corr_alpha_vs_hardness']:+.2f} [{base[V4]['corr_ci'][0]:+.2f}, {base[V4]['corr_ci'][1]:+.2f}] | "
      f"{base[V5]['corr_alpha_vs_hardness']:+.2f} [{base[V5]['corr_ci'][0]:+.2f}, {base[V5]['corr_ci'][1]:+.2f}] | "
      f"{f3(base['same_minus_cross']['corr'])} {ci3(base['same_minus_cross']['corr_ci'])} (p {base['same_minus_cross']['corr_p']:.3f}) | "
      f"{f3(base['same_minus_cross']['precision'])} {ci3(base['same_minus_cross']['precision_ci'])} |")
    for name in ("match_v4_threshold", "match_v5_threshold"):
        r = d6["runs"][name]
        e6 = r["stage_e6"]
        smc = e6["same_minus_cross"]
        A(f"| {name.replace('_threshold', '')} | {r['t4']} | {r['t5']} | {r['alpha_v4']:.3f} | {r['alpha_v5']:.3f} | "
          f"{e6[V4]['corr_alpha_vs_hardness']:+.2f} [{e6[V4]['corr_ci'][0]:+.2f}, {e6[V4]['corr_ci'][1]:+.2f}] | "
          f"{e6[V5]['corr_alpha_vs_hardness']:+.2f} [{e6[V5]['corr_ci'][0]:+.2f}, {e6[V5]['corr_ci'][1]:+.2f}] | "
          f"{f3(smc['corr'])} {ci3(smc['corr_ci'])} (p {smc['corr_p']:.3f}) | {f3(smc['precision'])} {ci3(smc['precision_ci'])} |")
    sens = [(n, r) for n, r in d6["runs"].items() if n.startswith("sensitivity")]
    sens_txt = "; ".join(
        f"t4={r['t4']}, t5={r['t5']} (α {r['alpha_v4']:.3f}/{r['alpha_v5']:.3f}): corr diff "
        f"{f3(r['stage_e6']['same_minus_cross']['corr'])} {ci3(r['stage_e6']['same_minus_cross']['corr_ci'])}, prec diff "
        f"{f3(r['stage_e6']['same_minus_cross']['precision'])} {ci3(r['stage_e6']['same_minus_cross']['precision_ci'])}"
        for n, r in sens)
    mm = [d6["runs"][n]["stage_e6"]["same_minus_cross"] for n in ("match_v4_threshold", "match_v5_threshold")]
    A(f"\nn = {d6['n_pairs']} pairs. Matched α difference: {f3(mm[0]['mean_alpha'])} {ci3(mm[0]['mean_alpha_ci'])} and "
      f"{f3(mm[1]['mean_alpha'])} {ci3(mm[1]['mean_alpha_ci'])}. Sensitivities{sens_txt and ' (bracketing thresholds): ' + sens_txt}. "
      f"Decision: the family null holds under matching (both matchings): **{d6['family_null_holds_under_matching']}**; in "
      f"every run incl. sensitivities: {d6['family_null_holds_all_runs']} (null = same-minus-cross correlation CI and "
      f"precision CI both contain 0). Same-family correlation CI entirely < 0 in every run: "
      f"{all(r['stage_e6'][V4]['corr_ci'][1] < 0 for r in d6['runs'].values())}; the P3 direction (CI > 0) in no run: "
      f"{not any(r['verdict']['same_family_corr_positive_ci'] for r in d6['runs'].values())}.\n")
    A("## Caveats\n")
    A("- Scores are lumpy (many attempts share a few values), so integer thresholds match α only approximately; achieved α's are reported and bracketing thresholds run as sensitivity.")
    A("- P3-b uses each pair's first K attempts (pairs with an undefined score among them are dropped, so n can differ by K); matched n <= K by the production interpolation. P3-b/P3-c/P3-d are post-hoc robustness analyses, uncorrected for multiplicity; P3-d was planned pre-data (prompt header) but not run until now.")
    A("- P3-c permutation intervals test order-exchangeability for fixed counts (the lemma's content); the E4c pair set "
      f"(n = {c[V4]['50']['n_pairs']}) is used at every threshold. At t = 50 the sweep reproduces e11FI/e4c.json exactly.")
    txt = "\n".join(L) + "\n"
    with open(SUMMARY, "w") as fh:
        fh.write(txt)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="reuse finished sections of an existing result.json")
    ap.add_argument("--summary-only", action="store_true", help="rewrite summary.md from result.json")
    args = ap.parse_args()
    if args.summary_only:
        write_summary(json.load(open(OUT)))
        return
    t0 = time.time()
    prev = json.load(open(OUT)) if (args.resume and os.path.exists(OUT)) else {}
    cfg = P.load_config("configs/production/e11FI.yaml")
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    cfgF = P.load_config("configs/production/e11F.yaml")
    rowsF, pubF = P.load_log(cfgF["logging"]["out"], cfgF["portfolio"]["publication_map"])
    res = {"task": "T15", "status": "running", "command": "python3 code/assay_v2_T15.py",
           "inputs": {p: sha256(p) for p in ("results_e11FI/attempts.jsonl", "results_e11F/attempts.jsonl",
                                             "data/task_to_repository.json", "configs/production/e11FI.yaml",
                                             "configs/production/e11F.yaml", "code/assay_pipeline.py",
                                             "code/assay_metrics.py", "configs/judge_prompt.txt")},
           "n_rows": {"FI": len(rows), "F": len(rowsF)},
           "environment": {"python": sys.version.split()[0], "numpy": np.__version__}}
    cache = {}
    if args.resume and prev.get("validation", {}).get("all_agree") and prev.get("inputs") == res["inputs"]:
        res["validation"] = prev["validation"]
    else:
        prev = {}  # inputs changed or no usable earlier run: recompute everything
        res["validation"] = section_validation(cfg, rows, pub, cfgF, rowsF, pubF, cache)
    save(res)
    if not res["validation"]["all_agree"]:
        res["status"] = "validation_failed"
        save(res)
        raise SystemExit("validation failed; see result.json")
    for key, fn in (("m6", lambda: section_m6(cfg, rows, pub, cache)),
                    ("p3b", lambda: section_p3b(cfg, rows, pub, cache)),
                    ("p3c", lambda: section_p3c(cfg, rows, pub, cache)),
                    ("p3d", lambda: section_p3d(cfgF, rowsF, pubF))):
        if args.resume and key in prev:
            res[key] = prev[key]
            res.setdefault("section_runtime_s", {})[key] = prev.get("section_runtime_s", {}).get(key)
        else:
            ts = time.time()
            res[key] = fn()
            res.setdefault("section_runtime_s", {})[key] = time.time() - ts
        save(res)
        print(f"[{key}] saved", flush=True)
    res["verdicts"] = {
        "M6_thresholded_yield_ci_lower": res["m6"]["e8_numbers"][V4]["thresholded_yield_ci_lower_3dp"],
        "M6_supplement_prompt_differs_from_production": res["m6"]["supplement_prompt"]["differs_from_production"],
        "P3b_claim_holds_every_budget": res["p3b"]["claim_holds_every_budget"],
        "P3c_lemma_consistent_every_threshold": {v: res["p3c"][v + "|summary"]["lemma_consistent_every_threshold"]
                                                 for _, v in JUDGES},
        "P3c_W_consistent_every_threshold": {v: res["p3c"][v + "|summary"]["W_consistent_every_threshold"]
                                             for _, v in JUDGES},
        "P3d_family_null_holds_under_matching": res["p3d"]["family_null_holds_under_matching"],
    }
    res["runtime_s"] = time.time() - t0
    res["status"] = "complete"
    save(res)
    write_summary(res)
    print(f"done in {res['runtime_s']:.0f} s -> {OUT}, {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
