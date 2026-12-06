#!/usr/bin/env python3
"""T13 -- is the scaffold effect on the judges' false accepts compositional?

REDFLAGS / ledger P1-b. results/e11.json scaffold_within_judge_model.FI shows
that, with judge model and solver backbone fixed, the judges accept a
self-debugging agent's WRONG attempts 0.07-0.17 more often than a direct
agent's. Alternative explanation tested here: self-debugging agents' wrong
programs more often run and write their declared output (v1 / v2), and the
judges accept such outputs whoever wrote them (composition), versus repair
making a wrong program look right (susceptibility).

Steps (all on results_e11FI/attempts.jsonl, the primary log; nothing edited):
 1. validation: reproduce the 4 cells x {wrong_alpha, correct_eta} FI
    contrasts of results/e11.json (estimate, CI, p, n) with abs diff < 1e-9.
 2. composition: share of wrong attempts with v1_executes / v2_schema,
    self-debug minus direct, same within-task weighted estimator.
 3. Delta-alpha restricted to wrong attempts with v1 = True, v2 = True
    (and v2 = False for completeness), same estimator and bootstrap.
 4. exact shift-share (Kitagawa) decomposition of the unrestricted
    Delta-alpha into a v2-composition part and a within-stratum part.
 5. decision gate.  6. Table 1 panel B values.

Estimator (identical to the nested scaffold() in assay_pipeline.stage_e11):
  D = sum_t w_t (mean_debug,t - mean_direct,t) / sum_t w_t,
  w_t = min(n_debug,t, n_direct,t), over tasks with both agents present;
  CI = 2.5/97.5% quantiles of D over nb = 2000 repository (30-cluster)
  bootstrap resamples, seed 7, exactly the production draw sequence
  (np.random.default_rng(7).integers(0, K, K) per draw over the sorted
  clusters present in the analysed attempt set). A resampled task that
  appears m times enters with weight m * w_t and unchanged means, which is
  what the production list-based code computes; the vectorised version here
  is checked against the literal production code (P.cluster_bootstrap_p
  with a verbatim copy of scaffold.D) on the first draws of every contrast.

Run from the project root:  python3 code/assay_v2_T13.py
"""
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

OUT_DIR = os.path.join(ROOT, "results_v2", "T13")
CFG_PATH = "configs/production/e11FI.yaml"
E11_PATH = "results/e11.json"
TOL = 1e-9
LITERAL_DRAWS = int(os.environ.get("T13_LITERAL_DRAWS", "100"))

JUDGES = {"DeepSeek": "deepseek/deepseek-v4-pro-0813", "Claude": "anthropic/claude-sonnet-5"}
SOLVERS = {"DeepSeek": ("a1", "a2"), "Claude": ("a3", "a4")}      # (direct, self-debug)
E11_SOLVER_KEY = {"DeepSeek": "DeepSeek", "Claude": "Anthropic"}
CELLS = [("DeepSeek", "DeepSeek"), ("DeepSeek", "Claude"),
         ("Claude", "Claude"), ("Claude", "DeepSeek")]          # (judge, solver), Table 1 order


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(obj, name="result.json"):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = os.path.join(OUT_DIR, name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    os.replace(tmp, os.path.join(OUT_DIR, name))


# --------------------------------------------------------------------------
# data
cfg = P.load_config(CFG_PATH)
nb = cfg["analysis"]["bootstrap"]["resamples"] // 5
SEED = cfg["analysis"]["bootstrap"]["seed"]
rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
R = {kf(r): r for r in rows}
assert len(R) == len(rows) == 4080, (len(R), len(rows))
KEYS = sorted(R)                      # production order (stage_e11: keys = sorted(R))
items = lambda ks: [(k.split("|")[0], k.split("|")[1]) for k in ks]


def judge_acc(model):
    """Judge model m's FI verdict: v4 if m judged this agent as v4, else v5. None kept."""
    out = {}
    for k, r in R.items():
        v = "v4_judge_same_family" if r["judge_models"]["v4"] == model else "v5_judge_cross_family"
        assert r["judge_models"]["v4" if v.startswith("v4") else "v5"] == model
        out[k] = r["verifiers"].get(v)
    return out


ACC = {j: judge_acc(m) for j, m in JUDGES.items()}
V1 = {k: r["verifiers"].get("v1_executes") for k, r in R.items()}
V2 = {k: r["verifiers"].get("v2_schema") for k, r in R.items()}
assert all(v is not None for v in V1.values()) and all(v is not None for v in V2.values())


# --------------------------------------------------------------------------
# bootstrap engine (production draw sequence, vectorised)
class Table:
    """Per-task, per-side counts of named bit arrays over an attempt set ks."""

    def __init__(self, ks, direct, debug, bits):
        self.ks = ks
        self.n_attempts = len(ks)
        self.clusters = sorted({pub[R[k]["task"]] for k in ks})   # = production `keys`
        cpos = {c: i for i, c in enumerate(self.clusters)}
        tasks = sorted({R[k]["task"] for k in ks}, key=lambda t: (len(t), t))
        self.n_tasks_any = len(tasks)
        tpos = {t: i for i, t in enumerate(tasks)}
        T = len(tasks)
        n = {"dbg": np.zeros(T), "dir": np.zeros(T)}
        s = {name: {"dbg": np.zeros(T), "dir": np.zeros(T)} for name in bits}
        for k in ks:
            r = R[k]
            side = "dbg" if r["agent"] == debug else "dir" if r["agent"] == direct else None
            assert side is not None
            i = tpos[r["task"]]
            n[side][i] += 1
            for name, b in bits.items():
                s[name][side][i] += bool(b[k])
        keep = (n["dbg"] > 0) & (n["dir"] > 0)
        self.tasks = [t for t, kp in zip(tasks, keep) if kp]
        self.cidx = np.array([cpos[pub[t]] for t in self.tasks], int)
        self.n = {sd: v[keep] for sd, v in n.items()}
        self.s = {name: {sd: v[keep] for sd, v in d.items()} for name, d in s.items()}
        self.w = np.minimum(self.n["dbg"], self.n["dir"])
        self.n_tasks = len(self.tasks)
        self.n_clusters = len(set(self.cidx.tolist()))
        self.n_attempts_used = int(self.n["dbg"].sum() + self.n["dir"].sum())

    def mult(self, nb_, seed):
        """(nb_ x T) task multiplicities for the production draw sequence."""
        rng = np.random.default_rng(seed)
        K = len(self.clusters)
        M = np.empty((nb_, K))
        for b in range(nb_):
            M[b] = np.bincount(rng.integers(0, K, K), minlength=K)
        return M[:, self.cidx]

    def rate(self, name, side):
        return self.s[name][side] / self.n[side]


def summarize(est, draws):
    """Exactly the tail of P.cluster_bootstrap_p."""
    a = np.asarray(draws, float)
    f = a[np.isfinite(a)]
    p = float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))) if len(f) else float("nan")
    return {"estimate": float(est), "ci": [float(np.nanquantile(a, .025)), float(np.nanquantile(a, .975))],
            "p": p, "boot_mean": float(np.nanmean(a)), "boot_nonfinite": int((~np.isfinite(a)).sum())}


def D_stat(tab, name, mt):
    diff = tab.rate(name, "dbg") - tab.rate(name, "dir")
    wm = mt * tab.w
    num, den = (wm * diff).sum(-1), wm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def contrast(ks, bits, name, direct, debug, nb_=None, seed=None):
    nb_ = nb if nb_ is None else nb_
    seed = SEED if seed is None else seed
    tab = Table(ks, direct, debug, {name: bits})
    est = float(D_stat(tab, name, np.ones(tab.n_tasks)))
    out = summarize(est, D_stat(tab, name, tab.mult(nb_, seed)))
    W = tab.w.sum()
    out.update({"n_attempts": tab.n_attempts, "n_attempts_in_contributing_tasks": tab.n_attempts_used,
                "n_debug": int(sum(R[k]["agent"] == debug for k in ks)),
                "n_direct": int(sum(R[k]["agent"] == direct for k in ks)),
                "n_tasks_contributing": tab.n_tasks, "n_tasks_any": tab.n_tasks_any,
                "n_clusters_contributing": tab.n_clusters, "n_clusters_resampled": len(tab.clusters),
                "weighted_level_debug": float((tab.w * tab.rate(name, "dbg")).sum() / W) if W else float("nan"),
                "weighted_level_direct": float((tab.w * tab.rate(name, "dir")).sum() / W) if W else float("nan"),
                "raw_level_debug": float(np.mean([bool(bits[k]) for k in ks if R[k]["agent"] == debug] or [np.nan])),
                "raw_level_direct": float(np.mean([bool(bits[k]) for k in ks if R[k]["agent"] == direct] or [np.nan]))})
    return out


def literal_check(ks, acc, direct, debug, nb_):
    """Verbatim copy of stage_e11.scaffold.D run through P.cluster_bootstrap_p,
    compared with the vectorised engine on the same first nb_ draws."""
    def D(i):
        sub = [ks[j] for j in i]
        num = den = 0.0
        for t in {R[k]["task"] for k in sub}:
            a = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == debug]
            b = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == direct]
            if a and b:
                w = min(len(a), len(b)); num += w * (np.mean(a) - np.mean(b)); den += w
        return num / den if den else float("nan")
    est = D(np.arange(len(ks)))
    m, lo, hi, p = P.cluster_bootstrap_p(items(ks), pub, D, nb_, SEED)
    fast = contrast(ks, acc, "b", direct, debug, nb_=nb_)
    diffs = [abs(est - fast["estimate"]), abs(lo - fast["ci"][0]), abs(hi - fast["ci"][1]),
             abs(m - fast["boot_mean"]), abs(p - fast["p"])]
    return {"draws": nb_, "literal": {"estimate": est, "ci": [lo, hi], "boot_mean": m, "p": p},
            "max_abs_diff": float(max(diffs)), "pass": bool(max(diffs) < TOL)}


def wrong_keys(judge, solver, extra=None):
    direct, debug = SOLVERS[solver]
    acc = ACC[judge]
    return [k for k in KEYS if R[k]["agent"] in (direct, debug) and acc.get(k) is not None
            and R[k]["correct"] is False and (extra is None or extra(k))]


def cell_name(j, s):
    return f"judge={j}|solver={s}"


# --------------------------------------------------------------------------
t0 = time.time()
PREV = None
_prev_file = os.path.join(OUT_DIR, "result.json")
if os.path.exists(_prev_file):
    try:
        _p = json.load(open(_prev_file))
        PREV = _p if _p.get("status") == "done" else None
    except (ValueError, OSError):
        PREV = None
res = {"task": "T13", "question": "Is the scaffold effect on the judges' false accepts compositional (v1/v2)?",
       "command": "python3 code/assay_v2_T13.py",
       "inputs": {p_: sha256(p_) for p_ in (cfg["logging"]["out"], E11_PATH,
                                            cfg["portfolio"]["publication_map"], CFG_PATH)},
       "settings": {"nb": nb, "seed": SEED, "bootstrap_unit": "repository (30 clusters)",
                    "tolerance": TOL, "literal_check_draws": LITERAL_DRAWS,
                    "judge_verdict": "v4_judge_same_family if judge_models.v4 == m else v5_judge_cross_family; None excluded",
                    "estimator": "sum_t w_t (mean_debug,t - mean_direct,t) / sum_t w_t, w_t = min(n_debug,t, n_direct,t)"},
       "status": "running"}

# 1. validation --------------------------------------------------------------
stored = json.load(open(E11_PATH))["scaffold_within_judge_model"]["FI"]
val = {}
ok = True
for j, s in CELLS:
    direct, debug = SOLVERS[s]
    st_cell = stored[JUDGES[j].split("/")[1]][E11_SOLVER_KEY[s]]
    val[cell_name(j, s)] = {}
    for side_name, side in (("wrong_alpha", False), ("correct_eta", True)):
        ks = [k for k in KEYS if R[k]["agent"] in (direct, debug) and ACC[j].get(k) is not None
              and R[k]["correct"] == side]
        c = contrast(ks, ACC[j], "acc", direct, debug)
        st = st_cell[side_name]
        d = {"estimate": abs(c["estimate"] - st["self_debug_minus_direct"]),
             "ci_lo": abs(c["ci"][0] - st["ci"][0]), "ci_hi": abs(c["ci"][1] - st["ci"][1]),
             "p": abs(c["p"] - st["p"]), "n": abs(c["n_attempts"] - st["n"])}
        passed = all(v < TOL for v in d.values())
        ok &= passed
        val[cell_name(j, s)][side_name] = {"stored": st, "reproduced": c, "abs_diff": d, "pass": passed}
        print(f"[validation] {cell_name(j, s)} {side_name}: {c['estimate']:+.4f} "
              f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] n={c['n_attempts']}  "
              f"max diff {max(d.values()):.2e} {'OK' if passed else 'FAIL'}", flush=True)
res["validation"] = {"cells": val, "all_pass": bool(ok),
                     "max_abs_diff": float(max(max(x["abs_diff"].values()) for c in val.values() for x in c.values()))}
save(res)
if not ok:
    res["status"] = "validation_failed"
    save(res)
    raise SystemExit("validation against results/e11.json failed; stopping")

# 2. composition -------------------------------------------------------------
comp = {}
for s, (direct, debug) in SOLVERS.items():
    ks = [k for k in KEYS if R[k]["agent"] in (direct, debug) and R[k]["correct"] is False]
    comp[f"solver={s}"] = {"v1_executes": contrast(ks, V1, "v1", direct, debug),
                           "v2_schema": contrast(ks, V2, "v2", direct, debug)}
    for nm in ("v1_executes", "v2_schema"):
        c = comp[f"solver={s}"][nm]
        print(f"[composition] solver={s} {nm}: direct {c['weighted_level_direct']:.3f} debug "
              f"{c['weighted_level_debug']:.3f}  diff {c['estimate']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] "
              f"n={c['n_attempts']} tasks={c['n_tasks_contributing']}", flush=True)
res["composition"] = comp
save(res)

# 3. restricted Delta-alpha --------------------------------------------------
strata = {"all_wrong": None, "v1_pass": lambda k: V1[k] is True,
          "v2_pass": lambda k: V2[k] is True, "v2_fail": lambda k: V2[k] is False}
restr = {}
for j, s in CELLS:
    direct, debug = SOLVERS[s]
    restr[cell_name(j, s)] = {}
    for st_name, f in strata.items():
        ks = wrong_keys(j, s, f)
        c = contrast(ks, ACC[j], "acc", direct, debug)
        restr[cell_name(j, s)][st_name] = c
        print(f"[restricted] {cell_name(j, s)} {st_name}: {c['estimate']:+.4f} [{c['ci'][0]:+.4f}, "
              f"{c['ci'][1]:+.4f}] n={c['n_attempts']} (dbg {c['n_debug']}, dir {c['n_direct']}) "
              f"tasks={c['n_tasks_contributing']} clusters={c['n_clusters_contributing']}", flush=True)
res["restricted_delta_alpha"] = restr
save(res)

# 4. shift-share decomposition -----------------------------------------------
DECOMP_FORMULA = (
    "Per cell, over wrong attempts with a defined verdict, tasks t with both agents, w_t = min(n_dbg,t, n_dir,t), "
    "W = sum_t w_t. For side s in {dbg, dir}: pi_s = sum_t w_t pi_s,t / W (share passing the stratum check, v2 or v1); "
    "A+_s = sum_t w_t P_s,t(accept & pass) / W; A-_s = sum_t w_t P_s,t(accept & fail) / W; alpha_s = A+_s + A-_s, so "
    "alpha_dbg - alpha_dir equals the unrestricted Delta-alpha exactly. Conditional acceptance a+_s = A+_s / pi_s, "
    "a-_s = A-_s / (1 - pi_s). Symmetric (Kitagawa) shift-share: Delta-alpha = (pi_dbg - pi_dir)(abar+ - abar-) "
    "[composition] + pibar (a+_dbg - a+_dir) + (1 - pibar)(a-_dbg - a-_dir) [within-stratum], bars = mean of the two "
    "sides. One-sided variants use the direct (or debug) agent's a+ - a- as the reference rates.")


def decomp_stats(tab, mt):
    wm = mt * tab.w
    W = wm.sum(-1)
    agg = lambda arr: (wm * arr).sum(-1) / W
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for sd in ("dbg", "dir"):
            pi = agg(tab.rate("pass", sd))
            Ap = agg(tab.rate("acc_pass", sd))
            Am = agg(tab.rate("acc_fail", sd))
            out[sd] = {"pi": pi, "A_plus": Ap, "A_minus": Am, "alpha": Ap + Am,
                       "a_plus": Ap / pi, "a_minus": Am / (1 - pi)}
        d, r = out["dbg"], out["dir"]
        dpi = d["pi"] - r["pi"]
        pibar = (d["pi"] + r["pi"]) / 2
        abp, abm = (d["a_plus"] + r["a_plus"]) / 2, (d["a_minus"] + r["a_minus"]) / 2
        # a_minus undefined (pi == 1) only when no failing attempts: then the minus term has weight 0
        abm_s = np.where(np.isfinite(abm), abm, 0.0)
        dam = np.where(np.isfinite(d["a_minus"] - r["a_minus"]), d["a_minus"] - r["a_minus"], 0.0)
        flat = {
            "total_delta_alpha": d["alpha"] - r["alpha"],
            "delta_pass_share": dpi,
            "composition_part": dpi * (abp - abm_s),
            "within_part": pibar * (d["a_plus"] - r["a_plus"]) + (1 - pibar) * dam,
            "within_pass_part": pibar * (d["a_plus"] - r["a_plus"]),
            "within_fail_part": (1 - pibar) * dam,
            "delta_a_plus": d["a_plus"] - r["a_plus"],
            "delta_a_minus": d["a_minus"] - r["a_minus"],
            "composition_part_ref_direct": dpi * (r["a_plus"] - np.where(np.isfinite(r["a_minus"]), r["a_minus"], 0.0)),
            "composition_part_ref_debug": dpi * (d["a_plus"] - np.where(np.isfinite(d["a_minus"]), d["a_minus"], 0.0)),
        }
    levels = {f"{k}_{sd}": out[sd][k] for sd in ("dbg", "dir") for k in ("pi", "a_plus", "a_minus", "alpha")}
    return flat, levels


decomp = {}
for check_name, CHK in (("v2_schema", V2), ("v1_executes", V1)):
    decomp[check_name] = {}
    for j, s in CELLS:
        direct, debug = SOLVERS[s]
        ks = wrong_keys(j, s)
        acc = ACC[j]
        bits = {"pass": {k: bool(CHK[k]) for k in ks},
                "acc_pass": {k: bool(acc[k]) and bool(CHK[k]) for k in ks},
                "acc_fail": {k: bool(acc[k]) and not bool(CHK[k]) for k in ks}}
        tab = Table(ks, direct, debug, bits)
        pt, lev = decomp_stats(tab, np.ones(tab.n_tasks))
        bt, _ = decomp_stats(tab, tab.mult(nb, SEED))
        cell = {k: summarize(float(pt[k]), bt[k]) for k in pt}
        cell["levels"] = {k: float(v) for k, v in lev.items()}
        tot = float(pt["total_delta_alpha"])
        cell["identity_residual"] = float(pt["total_delta_alpha"] - pt["composition_part"] - pt["within_part"])
        cell["composition_share_of_total"] = float(pt["composition_part"]) / tot if tot else float("nan")
        cell["check_total_equals_validated"] = abs(tot - restr[cell_name(j, s)]["all_wrong"]["estimate"])
        cell["check_total_ci_equals_validated"] = max(
            abs(a - b) for a, b in zip(cell["total_delta_alpha"]["ci"], restr[cell_name(j, s)]["all_wrong"]["ci"]))
        c2 = comp[f"solver={s}"][check_name]
        cell["check_delta_pass_equals_step2"] = (
            abs(float(pt["delta_pass_share"]) - c2["estimate"]) if c2["n_attempts"] == tab.n_attempts
            else f"not comparable: {tab.n_attempts} attempts here vs {c2['n_attempts']} in step 2 (undefined verdicts)")
        cell["n_attempts"] = tab.n_attempts
        cell["n_tasks_contributing"] = tab.n_tasks
        within_step3 = restr[cell_name(j, s)]["v2_pass" if check_name == "v2_schema" else "v1_pass"]
        cell["within_pass_delta_alpha_within_task_estimator"] = {
            k: within_step3[k] for k in ("estimate", "ci", "p", "n_attempts", "n_tasks_contributing")}
        assert abs(cell["identity_residual"]) < 1e-12, cell["identity_residual"]
        assert cell["check_total_equals_validated"] < TOL and cell["check_total_ci_equals_validated"] < TOL
        decomp[check_name][cell_name(j, s)] = cell
        print(f"[decomp {check_name}] {cell_name(j, s)}: total {tot:+.4f} = composition "
              f"{pt['composition_part']:+.4f} [{cell['composition_part']['ci'][0]:+.4f}, "
              f"{cell['composition_part']['ci'][1]:+.4f}] + within {pt['within_part']:+.4f} "
              f"[{cell['within_part']['ci'][0]:+.4f}, {cell['within_part']['ci'][1]:+.4f}]  "
              f"share {cell['composition_share_of_total']:.2f}", flush=True)
res["decomposition"] = {"formula": DECOMP_FORMULA, **decomp}
save(res)

# 5. decision gate -----------------------------------------------------------
per_cell = {}
for j, s in CELLS:
    c = restr[cell_name(j, s)]["v2_pass"]
    per_cell[cell_name(j, s)] = {"within_v2_delta_alpha": c["estimate"], "ci": c["ci"],
                                 "persists": bool(c["ci"][0] > 0),
                                 "ratio_to_total": c["estimate"] / restr[cell_name(j, s)]["all_wrong"]["estimate"]}
for v in per_cell.values():
    v["reversed"] = bool(v["ci"][1] < 0)
n_persist = sum(v["persists"] for v in per_cell.values())
rev = [k for k, v in per_cell.items() if v["reversed"]]
if n_persist == len(CELLS):
    verdict = "PERSISTS"
    text = ("Delta-alpha persists within the v2-pass stratum in all four cells (CI lower bounds > 0): "
            "the scaffold changes more than whether code runs; mechanism open.")
elif n_persist == 0:
    verdict = "VANISHES"
    text = ("No cell keeps a positive Delta-alpha within the v2-pass stratum (no CI above 0"
            + (f"; {len(rev)} cell(s) reverse sign with CI below 0: {', '.join(rev)}" if rev else "")
            + "): the scaffold raises alpha by producing wrong programs that run and write output.")
else:
    verdict = "MIXED"
    text = (f"Delta-alpha persists within the v2-pass stratum (CI > 0) in {n_persist} of 4 cells: "
            + ", ".join(k for k, v in per_cell.items() if v["persists"]) + "; in the others it does not.")
res["decision_gate"] = {
    "rule": ("Test = within-task Delta-alpha on wrong attempts with v2_schema = True (step 3). PERSISTS if its CI "
             "lies above 0 in all 4 judge x solver cells ('the scaffold changes more than whether code runs; "
             "mechanism open'); VANISHES if its CI lies above 0 in none ('the scaffold raises alpha by producing "
             "wrong programs that run and write output'); MIXED otherwise, reported per cell. Cells whose CI lies "
             "below 0 are flagged as reversed."),
    "per_cell": per_cell, "n_cells_persist": n_persist, "reversed_cells": rev,
    "verdict": verdict, "statement": text,
    "unrestricted_delta_alpha_ci_above_0_cells": sum(restr[cell_name(j, s)]["all_wrong"]["ci"][0] > 0 for j, s in CELLS),
    "contribution_2": ("Contribution 2 still holds: acceptance rates measured on one agent do not transfer to another agent on the "
                       "same tasks with the same judge and backbone (unrestricted FI Delta-alpha CI above 0 in "
                       f"{sum(restr[cell_name(j, s)]['all_wrong']['ci'][0] > 0 for j, s in CELLS)} of 4 cells), "
                       "because alpha is a property of the judge AND the agent's mix of wrong attempts. The gate only "
                       "decides the mechanism wording: "
                       + ("the agent-specific alpha is carried by how many wrong programs run and write output, not "
                          "by the judge being fooled by repaired code (no susceptibility claim)." if verdict == "VANISHES"
                          else "the scaffold changes more than whether code runs; the mechanism stays open."))}
save(res)

# 6. Table 1 panel B ---------------------------------------------------------
panel = []
for j, s in CELLS:
    a = val[cell_name(j, s)]["wrong_alpha"]["reproduced"]
    e = val[cell_name(j, s)]["correct_eta"]["reproduced"]
    panel.append({"judge": j, "solver": s, "delta_eta": round(e["estimate"], 2),
                  "delta_alpha": round(a["estimate"], 2),
                  "delta_alpha_ci": [round(a["ci"][0], 2), round(a["ci"][1], 2)],
                  "delta_eta_ci": [round(e["ci"][0], 2), round(e["ci"][1], 2)],
                  "n_wrong": a["n_attempts"], "n_correct": e["n_attempts"],
                  "tasks_wrong": a["n_tasks_contributing"], "tasks_correct": e["n_tasks_contributing"],
                  "latex_row": f"{j} & {s} & {e['estimate']:+.2f} & {a['estimate']:+.2f} & "
                               f"[{a['ci'][0]:.2f}, {a['ci'][1]:.2f}] \\\\"})
res["table1_panelB"] = panel
save(res)

# literal-code equivalence on the first draws of every contrast -------------
lit = {}
for j, s in CELLS:
    direct, debug = SOLVERS[s]
    for st_name in ("all_wrong", "v1_pass", "v2_pass"):
        ks = wrong_keys(j, s, strata[st_name])
        lit[f"{cell_name(j, s)}|{st_name}"] = literal_check(ks, ACC[j], direct, debug, LITERAL_DRAWS)
    ks = [k for k in KEYS if R[k]["agent"] in (direct, debug) and ACC[j].get(k) is not None and R[k]["correct"]]
    lit[f"{cell_name(j, s)}|correct_eta"] = literal_check(ks, ACC[j], direct, debug, LITERAL_DRAWS)
for s, (direct, debug) in SOLVERS.items():
    ks = [k for k in KEYS if R[k]["agent"] in (direct, debug) and R[k]["correct"] is False]
    for nm, B in (("v1_executes", V1), ("v2_schema", V2)):
        lit[f"composition|solver={s}|{nm}"] = literal_check(ks, B, direct, debug, LITERAL_DRAWS)
res["validation"]["literal_production_code_equivalence"] = {
    "what": ("verbatim copy of stage_e11.scaffold.D through P.cluster_bootstrap_p vs the vectorised engine, "
             "same seed, first LITERAL_DRAWS draws"),
    "all_pass": bool(all(v["pass"] for v in lit.values())),
    "max_abs_diff": float(max(v["max_abs_diff"] for v in lit.values())), "contrasts": lit}
print(f"[literal] {len(lit)} contrasts, all pass: {res['validation']['literal_production_code_equivalence']['all_pass']}, "
      f"max diff {res['validation']['literal_production_code_equivalence']['max_abs_diff']:.2e}", flush=True)

# previous run check: a finished earlier result.json must agree with this run --------
if PREV is not None:
    def _numbers(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in ("runtime_seconds", "status", "previous_run_check"):
                    yield from _numbers(v, f"{path}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from _numbers(v, f"{path}[{i}]")
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            yield path, float(o)
    a, b = dict(_numbers(PREV)), dict(_numbers(json.loads(json.dumps(res, default=float))))
    common = sorted(set(a) & set(b))
    diffs = [abs(a[k] - b[k]) for k in common if np.isfinite(a[k]) and np.isfinite(b[k])]
    res["previous_run_check"] = {"compared_numbers": len(common), "missing_or_new": len(set(a) ^ set(b)),
                                 "max_abs_diff": float(max(diffs)) if diffs else 0.0,
                                 "pass": bool((not diffs or max(diffs) < TOL) and not (set(a) ^ set(b)))}
    print(f"[previous run] {res['previous_run_check']}", flush=True)
res["runtime_seconds"] = round(time.time() - t0, 1)
res["status"] = "done"
save(res)

# summary ------------------------------------------------------------------------
try:
    import assay_v2_T13_summary as S  # noqa: E402
    S.write_summary(res, os.path.join(OUT_DIR, "summary.md"))
    print(f"done in {res['runtime_seconds']} s; wrote {OUT_DIR}/result.json and summary.md", flush=True)
except ImportError:
    print(f"done in {res['runtime_seconds']} s; wrote {OUT_DIR}/result.json (summary helper missing)", flush=True)
