#!/usr/bin/env python3
"""T12 -- are the headline error rates (Table 1 panel A) and the scaffold effect
(panel B) driven by the 64 figure tasks, whose gold labels are GPT-4o judgments?

    python3 code/assay_v2_T12.py            # from the project root
    python3 code/assay_v2_T12.py --force    # recompute even if result.json exists

Reads (read-only): results_e11FI/attempts.jsonl (configs/production/e11FI.yaml), the
publication map, results_e11FI/e2.json, results/e11.json, results/e11_rejudge.jsonl
and results/attempts.jsonl (configs/production/default.yaml; only to check the FI source).
Writes only results_v2/T12/{result.json,result.partial.json,summary.md}.

Code path
  * Panel A: exactly stage_e2 (P.as_arrays -> M.estimate_verifier_rates ->
    P.cluster_bootstrap over repositories, 10,000 resamples, seed 7), applied to
    the row subset (figure_task True / False). eta and alpha CIs use the same
    resamples (same seed) as the margin CI. Undefined judge replies: the
    as_arrays convention (a pair with any undefined bit is dropped for that check).
  * Judge MODEL view: per attempt, the verdict of model m is v4 if
    judge_models.v4 == m else v5; then the same stage_e2 path.
  * Panel B: the nested scaffold() of P.stage_e11 (task-matched self-debug minus
    direct, weights min(n_debug, n_direct), nb = resamples // 5 = 2000, seed 7,
    P.cluster_bootstrap_p). The statistic is re-implemented with bincount for
    speed; it is checked against a literal copy of the production statistic.
Nothing is imputed. No network, no model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402

OUT = "results_v2/T12"
PARTIAL = os.path.join(OUT, "result.partial.json")
FINAL = os.path.join(OUT, "result.json")
SUMMARY = os.path.join(OUT, "summary.md")

CHECKS = ["v1_executes", "v2_schema", "v4_judge_same_family",
          "v5_judge_cross_family", "v6_schema_or_cross"]
FREE = ["v1_executes", "v2_schema", "v6_schema_or_cross"]
JUDGES = ["v4_judge_same_family", "v5_judge_cross_family"]
MODELS = {"deepseek/deepseek-v4-pro-0813": "DeepSeek-V4-Pro",
          "anthropic/claude-sonnet-5": "Claude-Sonnet-5"}
JM = {m: "jm_" + s for m, s in MODELS.items()}          # judge-model pseudo-checks
SOLVER_PAIRS = {"DeepSeek": ("a1", "a2"), "Anthropic": ("a3", "a4")}
SUBSETS = ("all", "nonfigure", "figure")
TOL = 1e-9
NAN = float("nan")


# --------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    if not (np.isfinite(a) and np.isfinite(b)):
        return (not np.isfinite(a)) and (not np.isfinite(b))
    return abs(a - b) < tol or abs(a - b) <= 1e-12 * max(abs(a), abs(b))


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    os.replace(tmp, path)


def boot(pairs, pub, fn, nb, seed):
    """P.cluster_bootstrap_p plus a count of non-finite resamples."""
    cnt = {"nan": 0}

    def g(idx):
        v = fn(idx)
        if not np.isfinite(v):
            cnt["nan"] += 1
        return v
    m, lo, hi, p = P.cluster_bootstrap_p(pairs, pub, g, nb, seed)
    return {"boot_mean": m, "ci": [lo, hi], "p": p, "nonfinite_resamples": cnt["nan"]}


def subset_rows(rows, name):
    if name == "all":
        return rows
    flag = (name == "figure")
    return [r for r in rows if bool(r["figure_task"]) == flag]


def add_judge_model_bits(rows):
    """Copy rows with verifiers[jm_<model>] = verdict of judge MODEL m (FI log)."""
    out = []
    for r in rows:
        v = dict(r["verifiers"])
        jm = r["judge_models"]
        assert set(MODELS) == {jm["v4"], jm["v5"]}, jm
        for m, col in JM.items():
            v[col] = v["v4_judge_same_family"] if jm["v4"] == m else v["v5_judge_cross_family"]
        rr = dict(r)
        rr["verifiers"] = v
        out.append(rr)
    return out


# ------------------------------------------------------------------ panel A
def panel_a_check(rows_sub, pub, v, K, bs, do_boot=True):
    pairs, corr, acc, notes = P.as_arrays(rows_sub, v, K)
    est = M.estimate_verifier_rates(corr.ravel(), acc.ravel())

    def margin(idx):  # verbatim from stage_e2
        c, a = corr[idx].ravel(), acc[idx].ravel()
        if c.sum() == 0 or (~c).sum() == 0:
            return float("nan")
        return float(a[c].mean() - a[~c].mean())

    def eta(idx):
        c, a = corr[idx].ravel(), acc[idx].ravel()
        return float(a[c].mean()) if c.sum() else float("nan")

    def alpha(idx):
        c, a = corr[idx].ravel(), acc[idx].ravel()
        return float(a[~c].mean()) if (~c).sum() else float("nan")

    res = {"eta": est["eta"], "alpha": est["alpha"], "margin": est["gap"],
           "n_attempts": int(corr.size), "n_correct": est["n_correct"],
           "n_incorrect": est["n_incorrect"], "n_pairs": len(pairs),
           "n_tasks": len({t for _, t in pairs}),
           "n_clusters": len({pub[t] for _, t in pairs}), **notes}
    if do_boot:
        for name, fn in (("margin", margin), ("eta", eta), ("alpha", alpha)):
            b = boot(pairs, pub, fn, bs["resamples"], bs["seed"])
            res[name + "_ci"] = b["ci"]
            res[name + "_boot_mean"] = b["boot_mean"]
            res[name + "_nonfinite_resamples"] = b["nonfinite_resamples"]
        res["identified"] = not (res["margin_ci"][0] <= 0 <= res["margin_ci"][1])
    return res


def alpha_contrast(rows_sub, pub, f, j, K, bs, do_boot=True):
    """alpha(f) - alpha(j) on wrong attempts of pairs where both checks are defined."""
    pf, cf, af, _ = P.as_arrays(rows_sub, f, K)
    pj, cj, aj, _ = P.as_arrays(rows_sub, j, K)
    common = sorted(set(pf) & set(pj))
    fi = {p: i for i, p in enumerate(pf)}
    ji = {p: i for i, p in enumerate(pj)}
    C = cf[[fi[p] for p in common]]
    assert (C == cj[[ji[p] for p in common]]).all()
    AF, AJ = af[[fi[p] for p in common]], aj[[ji[p] for p in common]]

    def d(idx):
        w = ~C[idx].ravel()
        if not w.any():
            return float("nan")
        return float(AF[idx].ravel()[w].mean() - AJ[idx].ravel()[w].mean())

    def dm(idx):  # margin(judge) - margin(free) on the same attempts
        c = C[idx].ravel()
        if c.sum() == 0 or (~c).sum() == 0:
            return float("nan")
        af_, aj_ = AF[idx].ravel(), AJ[idx].ravel()
        return float((aj_[c].mean() - aj_[~c].mean()) - (af_[c].mean() - af_[~c].mean()))

    res = {"alpha_free": float(AF.ravel()[~C.ravel()].mean()),
           "alpha_judge": float(AJ.ravel()[~C.ravel()].mean()),
           "diff": d(np.arange(len(common))), "n_pairs": len(common),
           "n_incorrect": int((~C).sum()), "n_correct": int(C.sum()),
           "n_tasks": len({t for _, t in common}),
           "n_clusters": len({pub[t] for _, t in common}),
           "margin_judge_minus_free": dm(np.arange(len(common)))}
    if do_boot:
        b = boot(common, pub, d, bs["resamples"], bs["seed"])
        res.update({"ci": b["ci"], "p": b["p"], "nonfinite_resamples": b["nonfinite_resamples"]})
        b = boot(common, pub, dm, bs["resamples"], bs["seed"])
        res.update({"margin_judge_minus_free_ci": b["ci"], "margin_judge_minus_free_p": b["p"],
                    "margin_judge_minus_free_nonfinite": b["nonfinite_resamples"]})
    return res


# ------------------------------------------------------------------ panel B
def scaffold_literal_D(R, ks, acc, direct, debug, i):
    """Verbatim copy of D inside stage_e11.scaffold (slow; used as a check)."""
    sub = [ks[j] for j in i]
    num = den = 0.0
    for t in {R[k]["task"] for k in sub}:
        a = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == debug]
        b = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == direct]
        if a and b:
            w = min(len(a), len(b)); num += w * (np.mean(a) - np.mean(b)); den += w
    return num / den if den else float("nan")


def scaffold(R, keys, acc, direct, debug, side, pub, nb, seed, do_boot=True, literal_checks=0):
    ks = [k for k in keys if R[k]["agent"] in (direct, debug) and acc.get(k) is not None
          and R[k]["correct"] == side]
    tasks = sorted({R[k]["task"] for k in ks})
    tix = {t: n for n, t in enumerate(tasks)}
    T = len(tasks)
    ti = np.array([tix[R[k]["task"]] for k in ks], int)
    isdbg = np.array([R[k]["agent"] == debug for k in ks], int)
    av = np.array([bool(acc[k]) for k in ks], float)

    def D(i):
        i = np.asarray(i, int)
        code = ti[i] * 2 + isdbg[i]
        n = np.bincount(code, minlength=2 * T).reshape(T, 2)
        s = np.bincount(code, weights=av[i], minlength=2 * T).reshape(T, 2)
        ok = (n[:, 0] > 0) & (n[:, 1] > 0)
        if not ok.any():
            return float("nan")
        w = np.minimum(n[ok, 0], n[ok, 1]).astype(float)
        diff = s[ok, 1] / n[ok, 1] - s[ok, 0] / n[ok, 0]
        return float((w * diff).sum() / w.sum())

    items = [(R[k]["agent"], R[k]["task"]) for k in ks]
    est = D(np.arange(len(ks)))
    both = sum(1 for t in range(T) if (ti[isdbg == 1] == t).any() and (ti[isdbg == 0] == t).any())
    res = {"n": len(ks), "self_debug_minus_direct": est,
           "n_tasks_matched": int(both), "n_tasks": T,
           "n_clusters": len({pub[t] for t in tasks})}
    if literal_checks:
        # literal production statistic on the point sample and on random cluster draws
        rng = np.random.default_rng(12345)
        groups = defaultdict(list)
        for j, (_, t) in enumerate(items):
            groups[pub[t]].append(j)
        gk = sorted(groups)
        worst = abs(scaffold_literal_D(R, ks, acc, direct, debug, np.arange(len(ks))) - est)
        for _ in range(literal_checks):
            pick = rng.integers(0, len(gk), len(gk))
            idx = np.array([j for g in pick for j in groups[gk[g]]])
            lv, fv = scaffold_literal_D(R, ks, acc, direct, debug, idx), D(idx)
            worst = max(worst, 0.0 if (np.isnan(lv) and np.isnan(fv)) else abs(lv - fv))
        res["literal_vs_fast_max_abs_diff"] = float(worst)
    if do_boot:
        b = boot(items, pub, D, nb, seed)
        res.update({"ci": b["ci"], "p": b["p"], "nonfinite_resamples": b["nonfinite_resamples"]})
    return res


def panel_b(R, keys, fi_src, pub, nb, seed, do_boot=True, literal_checks=0):
    out = {}
    for m in MODELS:
        short = m.split("/")[1]
        out[short] = {}
        for fam, (d_, s_) in SOLVER_PAIRS.items():
            out[short][fam] = {
                "wrong_alpha": scaffold(R, keys, fi_src[m], d_, s_, False, pub, nb, seed,
                                        do_boot, literal_checks),
                "correct_eta": scaffold(R, keys, fi_src[m], d_, s_, True, pub, nb, seed,
                                        do_boot, literal_checks)}
    return out


# ------------------------------------------------------------------ main
def load_inputs():
    cfg = P.load_config("configs/production/e11FI.yaml")
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    return cfg, rows, pub


def fi_sources(rows):
    kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
    R = {kf(r): r for r in rows}
    src = {m: {} for m in MODELS}
    for k, r in R.items():
        jm = r["judge_models"]
        for m in MODELS:
            src[m][k] = (r["verifiers"]["v4_judge_same_family"] if jm["v4"] == m
                         else r["verifiers"]["v5_judge_cross_family"])
    return R, sorted(R), src


def check_fi_source_against_rejudge(R, keys, src):
    """srcs['FI'] of stage_e11 (rejudge file + F fallback, default log keys) vs the FI log."""
    cfg0 = P.load_config("configs/production/default.yaml")
    rows0, _ = P.load_log(cfg0["logging"]["out"], cfg0["portfolio"]["publication_map"])
    kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
    R0 = {kf(r): r for r in rows0}
    V = defaultdict(dict)
    for line in open(cfg0["analysis"]["e11"]["out"]):
        d = json.loads(line)
        V[(d["cond"], d["model"])][d["key"]] = d["accept"]
    out = {"same_keys": set(R0) == set(R), "correct_label_mismatches":
           sum(R0[k]["correct"] != R[k]["correct"] for k in R),
           "figure_flag_mismatches": sum(R0[k]["figure_task"] != R[k]["figure_task"] for k in R)}
    for m, short in MODELS.items():
        prod = {k: (V[("FI", m)][k] if k in V[("FI", m)] else V[("F", m)].get(k)) for k in keys}
        out[short] = {"verdict_mismatches": sum(prod[k] != src[m][k] for k in keys),
                      "undefined": sum(src[m][k] is None for k in keys),
                      "n_FI_records": len(V[("FI", m)])}
    return out


def compute(force=False):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cfg, rows, pub = load_inputs()
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    nbB = bs["resamples"] // 5
    inputs = {p: sha256(p) for p in ("results_e11FI/attempts.jsonl", "configs/production/e11FI.yaml",
                                     cfg["portfolio"]["publication_map"],
                                     "results_e11FI/e2.json", "results/e11.json")}
    res = {}
    if os.path.exists(PARTIAL) and not force:
        old = json.load(open(PARTIAL))
        if old.get("inputs") == inputs:
            res = old
            print("[resume] reusing sections:", [k for k in res if k not in ("inputs",)])
    res["inputs"] = inputs
    res["meta"] = {"script": "code/assay_v2_T12.py", "config": "configs/production/e11FI.yaml",
                   "bootstrap_panelA": bs, "bootstrap_panelB_resamples": nbB,
                   "persistence_limit": K, "n_rows": len(rows)}
    rowsJ = add_judge_model_bits(rows)
    R, keys, src = fi_sources(rows)

    # counts per subset
    if "counts" not in res:
        res["counts"] = {}
        for s in SUBSETS:
            rs = subset_rows(rows, s)
            res["counts"][s] = {"attempts": len(rs), "pairs": len({(r["agent"], r["task"]) for r in rs}),
                                "tasks": len({r["task"] for r in rs}),
                                "clusters": len({pub[r["task"]] for r in rs}),
                                "correct": sum(r["correct"] for r in rs)}
        save(PARTIAL, res)

    # --- panel A (roles) + judge models, per subset
    for s in SUBSETS:
        key = f"panelA_{s}"
        rs = subset_rows(rowsJ, s)
        res.setdefault(key, {})
        for v in CHECKS + list(JM.values()):
            if v in res[key]:
                continue
            t1 = time.time()
            res[key][v] = panel_a_check(rs, pub, v, K, bs)
            print(f"[{key}] {v} done in {time.time() - t1:.1f}s", flush=True)
            save(PARTIAL, res)
        if s == "all" and "validation_panelA" not in res:
            # validation against the stored Table 1 panel A (results_e11FI/e2.json)
            e2 = json.load(open("results_e11FI/e2.json"))
            val = {}
            for v in CHECKS:
                a, b = res[key][v], e2[v]
                diffs = {"eta": abs(a["eta"] - b["eta"]), "alpha": abs(a["alpha"] - b["alpha"]),
                         "margin": abs(a["margin"] - b["margin"]),
                         "margin_ci_lo": abs(a["margin_ci"][0] - b["margin_ci"][0]),
                         "margin_ci_hi": abs(a["margin_ci"][1] - b["margin_ci"][1])}
                ok = all(close(a[f], b[f]) for f in ("eta", "alpha", "margin")) and \
                    all(close(a["margin_ci"][i], b["margin_ci"][i]) for i in (0, 1)) and \
                    a["undefined_pairs"] == b["undefined_pairs"] and a["identified"] == b["identified"]
                val[v] = {"max_abs_diff": max(diffs.values()), "ok": bool(ok)}
            res["validation_panelA"] = val
            save(PARTIAL, res)
            if not all(x["ok"] for x in val.values()):
                raise SystemExit(f"panel A validation FAILED: {val}")
            print("[validation] panel A reproduced:", {k: v["max_abs_diff"] for k, v in val.items()})

    # --- free-check vs judge alpha contrasts
    for s in SUBSETS:
        key = f"alpha_contrasts_{s}"
        rs = subset_rows(rowsJ, s)
        res.setdefault(key, {})
        for f in FREE:
            for j in JUDGES + list(JM.values()):
                if "margin_judge_minus_free_ci" in res[key].get(f"{f}-{j}", {}):
                    continue
                res[key][f"{f}-{j}"] = alpha_contrast(rs, pub, f, j, K, bs)
                save(PARTIAL, res)
        print(f"[{key}] done", flush=True)

    # --- panel B validation (pooled) and subsets
    if "validation_panelB" not in res:
        res["fi_source_check"] = check_fi_source_against_rejudge(R, keys, src)
        fsc = res["fi_source_check"]
        if not (fsc["same_keys"] and fsc["correct_label_mismatches"] == 0
                and all(fsc[s]["verdict_mismatches"] == 0 for s in MODELS.values())):
            print("[warn] FI log verdicts differ from stage_e11 srcs['FI']:", fsc)
        pb = panel_b(R, keys, src, pub, nbB, bs["seed"], True, literal_checks=20)
        e11 = json.load(open("results/e11.json"))["scaffold_within_judge_model"]["FI"]
        val = {}
        for short in pb:
            for fam in pb[short]:
                for side in ("wrong_alpha", "correct_eta"):
                    a, b = pb[short][fam][side], e11[short][fam][side]
                    ok = (a["n"] == b["n"] and close(a["self_debug_minus_direct"], b["self_debug_minus_direct"])
                          and all(close(a["ci"][i], b["ci"][i]) for i in (0, 1)) and close(a["p"], b["p"])
                          and a["literal_vs_fast_max_abs_diff"] < 1e-12)
                    val[f"{short}|{fam}|{side}"] = {
                        "max_abs_diff": max(abs(a["self_debug_minus_direct"] - b["self_debug_minus_direct"]),
                                            abs(a["ci"][0] - b["ci"][0]), abs(a["ci"][1] - b["ci"][1])),
                        "n": [a["n"], b["n"]], "literal_vs_fast": a["literal_vs_fast_max_abs_diff"],
                        "ok": bool(ok)}
        res["panelB_all"] = pb
        res["validation_panelB"] = val
        save(PARTIAL, res)
        if not all(x["ok"] for x in val.values()):
            raise SystemExit(f"panel B validation FAILED: {val}")
        print("[validation] panel B reproduced:", {k: v["max_abs_diff"] for k, v in val.items()}, flush=True)
    for s in ("nonfigure", "figure"):
        key = f"panelB_{s}"
        if key in res:
            continue
        flag = (s == "figure")
        ks = [k for k in keys if bool(R[k]["figure_task"]) == flag]
        res[key] = panel_b(R, ks, src, pub, nbB, bs["seed"], True)
        save(PARTIAL, res)
        print(f"[{key}] done", flush=True)

    res["gate"] = gate(res)
    res["complete"] = True
    res["runtime_seconds_this_run"] = time.time() - t0
    save(FINAL, res)
    write_summary(res)
    print(f"wrote {FINAL} and {SUMMARY} in {time.time() - t0:.1f}s")
    return res


# ------------------------------------------------------------------ gate
FAR = 0.10      # "far more": free-minus-judge alpha difference of at least 10 points
SMALL = 0.05    # "|Delta eta| small": at most 5 points in every cell


def gate(res):
    out = {"criteria": {
        "a1": f"every free check (v1,v2,v6) has alpha exceeding every judge role (v4,v5) by >= {FAR:.2f}, "
              "with the paired repository-bootstrap CI of the difference above 0",
        "a2": "every one of the five margin CIs excludes 0 (lower bound > 0)",
        "b1": "all four judge-model x solver-backbone Delta-alpha > 0 with CI lower bound > 0",
        "b2": f"all four |Delta-eta| <= {SMALL:.2f} (point estimate)"}}
    for s in SUBSETS:
        A, C, B = res[f"panelA_{s}"], res[f"alpha_contrasts_{s}"], res[f"panelB_{s}"]
        a1_items = {k: (v["diff"] >= FAR and v["ci"][0] > 0) for k, v in C.items()
                    if k.split("-", 1)[1] in JUDGES}
        a1_models = {k: (v["diff"] >= FAR and v["ci"][0] > 0) for k, v in C.items()
                     if k.split("-", 1)[1] in JM.values()}
        a2_items = {v: A[v]["margin_ci"][0] > 0 for v in CHECKS}
        a2_models = {v: A[v]["margin_ci"][0] > 0 for v in JM.values()}
        b1_items, b2_items = {}, {}
        for short in B:
            for fam in B[short]:
                wa, ce = B[short][fam]["wrong_alpha"], B[short][fam]["correct_eta"]
                b1_items[f"{short}|{fam}"] = wa["self_debug_minus_direct"] > 0 and wa["ci"][0] > 0
                b2_items[f"{short}|{fam}"] = abs(ce["self_debug_minus_direct"]) <= SMALL
        g = {"a1": all(a1_items.values()), "a1_items": a1_items,
             "a1_judge_models_info": a1_models,
             "a2": all(a2_items.values()), "a2_items": a2_items,
             "a2_judge_models_info": a2_models,
             "b1": all(b1_items.values()), "b1_items": b1_items,
             "b2": all(b2_items.values()), "b2_items": b2_items}
        g["a"] = g["a1"] and g["a2"]
        g["b"] = g["b1"] and g["b2"]
        g["holds"] = g["a"] and g["b"]
        out[s] = g
    nf = out["nonfigure"]
    if nf["holds"]:
        out["verdict"] = "the pattern holds on execution-graded tasks"
    else:
        failed = [p for p in ("a1", "a2", "b1", "b2") if not nf[p]]
        out["verdict"] = ("pattern FAILS on the 38 non-figure tasks for part(s) " + ", ".join(failed) +
                          ": Contribution 2 must be rescoped to 'rates measured against the "
                          "benchmark's grades' for that part")
        out["failed_parts_nonfigure"] = failed
    return out


# ------------------------------------------------------------------ summary
def f2(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.2f}"


def ci2(c):
    return f"[{f2(c[0])}, {f2(c[1])}]"


LABEL = {"v1_executes": "v1 executes", "v2_schema": "v2 schema", "v4_judge_same_family": "v4 judge same",
         "v5_judge_cross_family": "v5 judge cross", "v6_schema_or_cross": "v6 schema|cross",
         JM["deepseek/deepseek-v4-pro-0813"]: "judge DeepSeek-V4-Pro",
         JM["anthropic/claude-sonnet-5"]: "judge Claude-Sonnet-5"}


def write_summary(res):
    cn = res["counts"]
    L = []
    L.append("# T12 -- Figure tasks vs execution-graded tasks (Table 1 panels A and B)\n")
    L.append("**Question.** Are Table 1's error rates and scaffold effect driven by the 64 figure tasks "
             "(GPT-4o gold labels)? **Data:** FI log `results_e11FI/attempts.jsonl`. **Command:** "
             "`python3 code/assay_v2_T12.py --force` (~1 min; without `--force` it verifies an existing "
             "result.json). Panel A = stage_e2 path (as_arrays, estimate_verifier_rates, repository bootstrap "
             "10,000, seed 7, over repositories present in the subset); judge-model rows use model m's verdict "
             "(v4 if judge_models.v4 == m else v5). Panel B = stage_e11 `scaffold()` (task-matched self-debug "
             "minus direct, weight min(n), 2,000 resamples, seed 7). "
             f"n: pooled {cn['all']['attempts']} attempts / {cn['all']['pairs']} pairs / {cn['all']['tasks']} tasks / "
             f"{cn['all']['clusters']} clusters; non-figure {cn['nonfigure']['attempts']} / {cn['nonfigure']['pairs']} / "
             f"{cn['nonfigure']['tasks']} / {cn['nonfigure']['clusters']}; figure {cn['figure']['attempts']} / "
             f"{cn['figure']['pairs']} / {cn['figure']['tasks']} / {cn['figure']['clusters']}.\n")
    va, vb = res["validation_panelA"], res["validation_panelB"]
    L.append(f"**Validation.** Panel A (5 checks: eta, alpha, margin, margin CI) reproduces results_e11FI/e2.json "
             f"(max abs diff {max(v['max_abs_diff'] for v in va.values()):.1e}); all 8 FI scaffold contrasts "
             f"(estimate, CI, p, n) reproduce results/e11.json (max abs diff "
             f"{max(v['max_abs_diff'] for v in vb.values()):.1e}); FI-log verdicts equal stage_e11 srcs['FI'] "
             "(mismatches: " + ", ".join(f"{s} {res['fi_source_check'][s]['verdict_mismatches']}"
                                         for s in MODELS.values()) + ").\n")
    L.append("**Panel A, 95% CIs** (alpha = P(accept | wrong); margin = eta - alpha). Pooled / non-figure (38 tasks) / figure (64 tasks).\n")
    L.append("| check | alpha pooled | alpha non-fig | alpha fig | margin pooled | margin non-fig | margin fig |")
    L.append("|---|---|---|---|---|---|---|")
    for v in CHECKS + list(JM.values()):
        a = [res[f"panelA_{s}"][v] for s in SUBSETS]
        L.append(f"| {LABEL[v]} | " + " | ".join(f"{f2(x['alpha'])} {ci2(x['alpha_ci'])}" for x in a) + " | " +
                 " | ".join(f"{f2(x['margin'])} {ci2(x['margin_ci'])}" for x in a) + " |")
    L.append("")
    L.append("eta (pooled / non-fig / fig): " + "; ".join(
        f"{LABEL[v]} " + " / ".join(f"{f2(res[f'panelA_{s}'][v]['eta'])} {ci2(res[f'panelA_{s}'][v]['eta_ci'])}"
                                    for s in SUBSETS)
        for v in ["v4_judge_same_family", "v5_judge_cross_family"] + list(JM.values())) +
        ". v1, v2, v6: eta = 1.00 in every subset. Wrong attempts (v1): " +
        " / ".join(str(res[f"panelA_{s}"]["v1_executes"]["n_incorrect"]) for s in SUBSETS) +
        "; correct: " + " / ".join(str(res[f"panelA_{s}"]["v1_executes"]["n_correct"]) for s in SUBSETS) + ".\n")
    L.append("**Panel B, FI** (self-debug minus direct, same backbone, same tasks; 95% CI). "
             "Pooled / non-figure / figure.\n")
    L.append("| judge model | solvers | Delta-alpha pooled | Delta-alpha non-fig | Delta-alpha fig | Delta-eta pooled | Delta-eta non-fig | Delta-eta fig |")
    L.append("|---|---|---|---|---|---|---|---|")
    for short in res["panelB_all"]:
        for fam in res["panelB_all"][short]:
            cells = [res[f"panelB_{s}"][short][fam] for s in SUBSETS]
            L.append(f"| {short} | {fam} | " + " | ".join(
                f"{f2(c['wrong_alpha']['self_debug_minus_direct'])} {ci2(c['wrong_alpha']['ci'])}" for c in cells) +
                " | " + " | ".join(
                f"{f2(c['correct_eta']['self_debug_minus_direct'])} {ci2(c['correct_eta']['ci'])}" for c in cells) + " |")
    nfb = res["panelB_nonfigure"]
    ns = [(nfb[s][f]["wrong_alpha"]["n"], nfb[s][f]["correct_eta"]["n"], nfb[s][f]["wrong_alpha"]["n_tasks_matched"],
           nfb[s][f]["correct_eta"]["n_tasks_matched"]) for s in nfb for f in nfb[s]]
    L.append(f"\nNon-figure panel B n (wrong attempts / correct attempts / matched tasks wrong / matched tasks correct) "
             f"per cell: " + "; ".join(f"{a}/{b}/{c}/{d}" for a, b, c, d in ns) + ".\n")
    g = res["gate"]
    L.append(f"**Decision gate.** a1: alpha(free) - alpha(judge) >= {FAR:.2f} with paired CI > 0 for all 6 "
             "(v1,v2,v6) x (v4,v5); a2: all five margin CIs > 0; b1: all four Delta-alpha CIs > 0; "
             f"b2: all four |Delta-eta| <= {SMALL:.2f}. " + "; ".join(
                 f"{s}: a1 {g[s]['a1']}, a2 {g[s]['a2']}, b1 {g[s]['b1']}, b2 {g[s]['b2']} -> "
                 f"{'holds' if g[s]['holds'] else 'fails'}" for s in SUBSETS) + ".")
    L.append(f"\n**Verdict: {g['verdict']}.**\n")
    L.append(notes_md(res))
    L.append(CAVEATS.format(shared=cn["nonfigure"]["clusters"] + cn["figure"]["clusters"] - cn["all"]["clusters"],
                            nf=cn["nonfigure"]["clusters"], fg=cn["figure"]["clusters"]))
    with open(SUMMARY, "w") as fh:
        fh.write("\n".join(L) + "\n")


def notes_md(res):
    """Data-driven fragility notes (non-figure unless stated)."""
    nf = res["panelB_nonfigure"]
    wa = {(m, f): nf[m][f]["wrong_alpha"] for m in nf for f in nf[m]}
    ce = {(m, f): nf[m][f]["correct_eta"] for m in nf for f in nf[m]}
    kmin = min(wa, key=lambda k: wa[k]["ci"][0])
    kdeta = max(ce, key=lambda k: abs(ce[k]["self_debug_minus_direct"]))
    kwide = max(ce, key=lambda k: ce[k]["ci"][1] - ce[k]["ci"][0])
    A = {s: res[f"panelA_{s}"] for s in SUBSETS}
    mc = lambda s, j: res[f"alpha_contrasts_{s}"][f"v1_executes-{j}"]
    parts = []
    parts.append(
        "(i) On non-figure tasks the judges reject many correct attempts (eta v4 "
        f"{f2(A['nonfigure']['v4_judge_same_family']['eta'])}, v5 {f2(A['nonfigure']['v5_judge_cross_family']['eta'])}; "
        f"pooled {f2(A['all']['v4_judge_same_family']['eta'])}), so the judges' margin advantage over v1 "
        "(margin(judge) - margin(v1), same attempts) is " + "; ".join(
            f"{s}: v4 {f2(mc(s, 'v4_judge_same_family')['margin_judge_minus_free'])} "
            f"{ci2(mc(s, 'v4_judge_same_family')['margin_judge_minus_free_ci'])}, v5 "
            f"{f2(mc(s, 'v5_judge_cross_family')['margin_judge_minus_free'])} "
            f"{ci2(mc(s, 'v5_judge_cross_family')['margin_judge_minus_free_ci'])}" for s in SUBSETS) +
        ". Not gated; a claim that judges SEPARATE better than free checks (larger margin) is not supported "
        "on the non-figure tasks.")
    bad = [LABEL[v] for v in JM.values() if A["nonfigure"][v]["margin_ci"][0] <= 0]
    if bad:
        parts.append("(ii) By judge MODEL, the non-figure margin CI includes 0 for " + ", ".join(
            f"{b} ({f2(A['nonfigure'][v]['margin'])} {ci2(A['nonfigure'][v]['margin_ci'])})"
            for b, v in zip(bad, [v for v in JM.values() if A['nonfigure'][v]['margin_ci'][0] <= 0])) +
            " (the gate uses the five checks by role, as in Table 1).")
    parts.append(f"(iii) Weakest b1 cell: judge {kmin[0]}, {kmin[1]} solvers, Delta-alpha "
                 f"{f2(wa[kmin]['self_debug_minus_direct'])} [{wa[kmin]['ci'][0]:.3f}, {f2(wa[kmin]['ci'][1])}] "
                 f"(bootstrap sign p = {wa[kmin]['p']:.3f}).")
    parts.append(f"(iv) b2 is a point-estimate statement: largest non-figure |Delta-eta| = "
                 f"{abs(ce[kdeta]['self_debug_minus_direct']):.3f} (judge {kdeta[0]}, {kdeta[1]} solvers) "
                 f"against the {SMALL:.2f} threshold; widest Delta-eta CI {ci2(ce[kwide]['ci'])} "
                 f"({ce[kwide]['n']} correct attempts, {ce[kwide]['n_tasks_matched']} matched tasks), so "
                 "effects of about 0.1 on eta are not excluded.")
    fg = res["gate"]["figure"]
    if not fg["b1"]:
        fails = [k for k, v in fg["b1_items"].items() if not v]
        parts.append("(v) Figure-only fails b1 in " + ", ".join(
            f"{k} ({f2(res['panelB_figure'][k.split('|')[0]][k.split('|')[1]]['wrong_alpha']['self_debug_minus_direct'])} "
            f"{ci2(res['panelB_figure'][k.split('|')[0]][k.split('|')[1]]['wrong_alpha']['ci'])})" for k in fails) +
            ": the scaffold effect is not a figure-task artefact.")
    return "**Fragility.** " + " ".join(parts) + "\n"


CAVEATS = ("**Caveats.** (1) Figure vs non-figure is not randomized: the subsets differ in domain, difficulty "
           "and repositories ({shared} repositories contribute to both), so a difference between them is not "
           "attributable to the GPT-4o grader alone; the gate asks only whether the pattern survives without "
           "any model-graded label. (2) Non-figure CIs rest on {nf} repository clusters (figure: {fg}); "
           "eta estimates rest on few correct attempts. (3) The 'far' (0.10) and 'small' (0.05) thresholds "
           "are fixed by this script, not pre-registered. (4) Panel B is descriptive (added 22 Sep, not "
           "pre-registered) and uses 2,000 resamples as in production. (5) Undefined judge replies follow "
           "the production conventions (panel A drops the pair; panel B drops the attempt).")


def verify_existing():
    """result.json exists: recompute point estimates only and compare (no bootstrap)."""
    res = json.load(open(FINAL))
    cfg, rows, pub = load_inputs()
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    inputs = {p: sha256(p) for p in res["inputs"]}
    bad = [p for p in inputs if inputs[p] != res["inputs"][p]]
    if bad:
        print("[verify] inputs changed since result.json was written:", bad, "-> recomputing")
        return compute(force=True)
    rowsJ = add_judge_model_bits(rows)
    worst = 0.0
    for s in SUBSETS:
        rs = subset_rows(rowsJ, s)
        for v in CHECKS + list(JM.values()):
            p = panel_a_check(rs, pub, v, K, bs, do_boot=False)
            for f in ("eta", "alpha", "margin"):
                worst = max(worst, abs(p[f] - res[f"panelA_{s}"][v][f]))
    R, keys, src = fi_sources(rows)
    for s in SUBSETS:
        flag = (s == "figure")
        ks = keys if s == "all" else [k for k in keys if bool(R[k]["figure_task"]) == flag]
        pb = panel_b(R, ks, src, pub, 0, 7, do_boot=False)
        for short in pb:
            for fam in pb[short]:
                for side in pb[short][fam]:
                    worst = max(worst, abs(pb[short][fam][side]["self_debug_minus_direct"] -
                                           res[f"panelB_{s}"][short][fam][side]["self_debug_minus_direct"]))
    ok = worst < TOL and res.get("complete")
    print(f"[verify] existing result.json point estimates max abs diff {worst:.2e}; ok={ok}")
    write_summary(res)
    if not ok:
        raise SystemExit("verification failed; rerun with --force")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute everything, ignoring earlier output")
    ap.add_argument("--resume", action="store_true",
                    help="recompute, reusing finished sections of result.partial.json")
    args = ap.parse_args()
    if args.resume:
        compute(force=False)
    elif os.path.exists(FINAL) and not args.force:
        verify_existing()
    else:
        compute(force=args.force)
