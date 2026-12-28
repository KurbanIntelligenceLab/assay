#!/usr/bin/env python3
"""Index against Uniform on the AIME log (Appendix A.10), replayed with the paper's production code.

    python3 index_replay.py --log aime

  * arrays   : assay_pipeline._e3_team_arrays via assay_v2_T16.build_data (None verdict -> reject)
  * panel A  : assay_v2_T16.prod_team, B = 3 (UNIFORM = round robin cap 3; FEWEST = Rotation,
               round robin cap 10; INDEX_q = Index, q-hat from the OTHER agents' logged accepts on the
               same task; ORACLE_r = descending true yield rate), one team per agent, budget 3 x T each
  * panel B  : assay_v2_T33.team_replay, budget 3 x n_agents x T (UNIFORM, ROTATION)
  * reference: accept bits AND gold-correct, policies unchanged
  * bootstrap: cluster draws over problems, seed 16, paired across policies.
Writes results_aime.json next to this script. Reads only.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402,F401
import assay_v2_T16 as T16  # noqa: E402
import assay_v2_T33 as T33  # noqa: E402

V4, V5 = "v4_judge_same_family", "v5_judge_cross_family"
T16.VERIFIERS = [V4, V5]          # only the two judges are needed (AIME has no v1/v2); in-memory only
K = 10
B_PER_PAIR = 3
BOOT_SEED = T16.BOOT_SEED          # 16
WORKERS = 10
POLS_A = ("UNIFORM", "FEWEST", "INDEX_q", "ORACLE_r")
PAPER_NAME = {"UNIFORM": "Uniform", "FEWEST": "Rotation", "INDEX_q": "Index", "ORACLE_r": "Oracle"}
JUDGES = {"sf": V4, "cf": V5}      # sf = paper's same-family judge, cf = cross-family judge
STATS_A = ("yield", "shipped", "truncated", "spent")

LOGS = {
    "aime": {"log": f"{ROOT}/aime/log/attempts.jsonl",
             "judged": f"{ROOT}/aime/log/judged.jsonl",
             "fix": f"{ROOT}/aime/log/judged_fix.jsonl"},
}


# ----------------------------------------------------------------------------- loading
def thr(s, t):
    return None if s is None else bool(s >= t)


def and_(*bits):
    if any(b is False for b in bits):
        return False
    if any(b is None for b in bits):
        return None
    return True


def load_aime(spec):
    """AIME rows in the production row shape. Verdict merge = eB_math/analyze.py load() (use_followup=True):
    judged.jsonl scores, overwritten by judged_fix.jsonl where the re-taken score is not None; accept = score >= 50.
    A verdict still missing after the merge is set to None and replayed as a reject by _e3_team_arrays."""
    J = {}
    for line in open(spec["judged"]):
        d = json.loads(line)
        J[(d["agent"], d["task"], d["attempt"])] = {"same": d["score_same"], "cross": d["score_cross"]}
    n_fix = {"roomy": 0, "followup": 0, "still_missing": 0}
    for line in open(spec["fix"]):
        d = json.loads(line)
        if d["score"] is None:
            n_fix["still_missing"] += 1
            continue
        n_fix[d["step"]] += 1
        J[(d["agent"], d["task"], d["attempt"])][d["role"]] = d["score"]
    raw = [json.loads(l) for l in open(spec["log"])]
    tids = sorted({r["task"] for r in raw})            # lexicographic id order, renamed 1..619
    ren = {t: str(i + 1) for i, t in enumerate(tids)}
    rows = []
    for r in raw:
        j = J[(r["agent"], r["task"], r["attempt"])]
        assert isinstance(r["correct"], bool)
        rows.append({"agent": r["agent"], "task": ren[r["task"]], "attempt": r["attempt"],
                     "correct": r["correct"], "orig_task": r["task"], "scaffold": r["scaffold"],
                     "backbone": r["backbone"],
                     "verifiers": {V4: thr(j["same"], 50), V5: thr(j["cross"], 50)},
                     "judge_scores": {"v4": j["same"], "v5": j["cross"]}})
    pub = {ren[t]: t for t in tids}                    # each problem is its own cluster
    n_missing = {"same": sum(1 for r in rows if r["judge_scores"]["v4"] is None),
                 "cross": sum(1 for r in rows if r["judge_scores"]["v5"] is None)}
    return rows, pub, {"verdict_fixes": n_fix, "missing_after_merge": n_missing,
                       "task_order": "lexicographic task id, renamed 1..619"}


def load(name):
    spec = LOGS[name]
    if name == "aime":
        return load_aime(spec)
    rows, pub = P.load_log(spec["log"], spec["pub"])
    miss = {"same": sum(1 for r in rows if r["verifiers"].get(V4) is None),
            "cross": sum(1 for r in rows if r["verifiers"].get(V5) is None)}
    return rows, pub, {"missing_verdicts": miss}


SPECS = {
    "sf50": lambda r: thr(r["judge_scores"].get("v4"), 50),
    "cf50": lambda r: thr(r["judge_scores"].get("v5"), 50),
    "and70": lambda r: and_(thr(r["judge_scores"].get("v4"), 70), thr(r["judge_scores"].get("v5"), 70)),
}


def prepare(rows, pub):
    d = T16.build_data(None, rows, pub)                # cfg is unused by build_data
    agents, tasks = d["agents"], d["tasks"]
    rows2 = copy.deepcopy(rows)
    for r in rows2:
        for k, f in SPECS.items():
            r["verifiers"]["X_" + k] = f(r)
    A = {}
    for k in SPECS:
        ag, tk, C, Ad = P._e3_team_arrays(rows2, "X_" + k, K)
        assert ag == agents and tk == tasks
        Cm = np.array([[C[(a, t)] for t in tasks] for a in agents])
        assert np.array_equal(Cm, d["C"])
        A[k] = np.array([[Ad[(a, t)] for t in tasks] for a in agents])
    # thresholded score at 50 must equal the logged production verdict arrays
    assert np.array_equal(A["sf50"], d["A"][V4]), "same-family >= 50 differs from logged verdicts"
    assert np.array_equal(A["cf50"], d["A"][V5]), "cross-family >= 50 differs from logged verdicts"
    return d, A


# ----------------------------------------------------------------------------- one replay of everything
def compute(d, A, idx):
    """All quantities for task index set idx. Returns a flat {key: value} dict."""
    C = d["C"]
    nA = C.shape[0]
    T = len(idx)
    out = {}
    for i in range(nA):
        cor = C[i][idx]
        for jn, v in JUDGES.items():
            acc = d["A"][v][i][idx]
            q, rh, rt = d["q"][v][i][idx], d["r_hat"][v][i][idx], d["r_true"][v][i][idx]
            res = T16.prod_team(cor, acc, q, rh, rt, B_PER_PAIR, POLS_A)
            for pol in POLS_A:
                for si, s in enumerate(STATS_A):
                    out[f"A|{i}|{jn}|{pol}|{s}"] = res[pol][si]
            ref = T16.prod_team(cor, acc & cor, q, rh, rt, B_PER_PAIR, ("UNIFORM", "FEWEST"))
            for pol in ("UNIFORM", "FEWEST"):
                for si, s in enumerate(STATS_A):
                    out[f"Aref|{i}|{jn}|{pol}|{s}"] = ref[pol][si]
    Cb = C[:, idx]
    budget_b = B_PER_PAIR * nA * T
    for vk, arr in (("sf50", A["sf50"]), ("and70", A["and70"])):
        for pol in ("UNIFORM", "ROTATION"):
            if vk == "and70" and pol == "ROTATION":
                continue
            y, sh, sp, _ = T33.team_replay(Cb, arr[:, idx], budget_b, pol)
            out[f"B|{vk}|{pol}|yield"] = y
            out[f"B|{vk}|{pol}|shipped"] = sh
            out[f"B|{vk}|{pol}|spent"] = sp
    return out


D = None
KEYS = None


def _init(data):
    global D
    D = data


def boot_worker(picks):
    d, A, keys = D["d"], D["A"], D["keys"]
    res = np.zeros((len(picks), len(keys)))
    for di, p in enumerate(picks):
        ix = T16.boot_index(d, p)
        o = compute(d, A, ix)
        res[di] = [o[k] for k in keys]
    return res


# ----------------------------------------------------------------------------- summaries
def ci(x):
    x = np.asarray(x, float)
    return [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]


def pval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))


def team_sum(get, teams, jn, pol, s, ref=False):
    pre = "Aref" if ref else "A"
    return sum(get(f"{pre}|{i}|{jn}|{pol}|{s}") for i in teams)


def summarise(point, BS, keys, teams, n_pairs):
    """Panel A tables for a team subset; point: dict; BS: (n_boot, n_keys) or None."""
    kix = {k: j for j, k in enumerate(keys)}
    gp = lambda k: point[k]
    gb = (lambda k: BS[:, kix[k]]) if BS is not None else None
    out = {}
    for jn in JUDGES:
        tab = {}
        for pol in POLS_A:
            y = team_sum(gp, teams, jn, pol, "yield"); sh = team_sum(gp, teams, jn, pol, "shipped")
            sp = team_sum(gp, teams, jn, pol, "spent"); tr = team_sum(gp, teams, jn, pol, "truncated")
            rec = {"policy": PAPER_NAME[pol], "yield": int(y), "wrong": int(sh - y), "shipped": int(sh),
                   "precision": round(y / sh, 4) if sh else None, "coverage": round(sh / n_pairs, 4),
                   "spent": int(sp), "truncated": int(tr)}
            if gb is not None:
                yb = team_sum(gb, teams, jn, pol, "yield"); sb = team_sum(gb, teams, jn, pol, "shipped")
                with np.errstate(invalid="ignore", divide="ignore"):
                    rec["yield_ci"] = ci(yb); rec["precision_ci"] = ci(yb / sb)
                if pol != "UNIFORM":
                    yu = team_sum(gb, teams, jn, "UNIFORM", "yield")
                    rec["delta_vs_Uniform"] = int(y - team_sum(gp, teams, jn, "UNIFORM", "yield"))
                    rec["delta_vs_Uniform_ci"] = ci(yb - yu)
                    rec["delta_vs_Uniform_p"] = pval(yb - yu)
                if pol in ("UNIFORM", "FEWEST"):
                    yr = team_sum(gp, teams, jn, pol, "yield", ref=True)
                    rec["reference_yield"] = int(yr)
                    rec["reference_spent"] = int(team_sum(gp, teams, jn, pol, "spent", ref=True))
                    rec["reference_gain"] = int(yr - y)
                    yrb = team_sum(gb, teams, jn, pol, "yield", ref=True)
                    rec["reference_gain_ci"] = ci(yrb - yb)
            else:
                if pol != "UNIFORM":
                    rec["delta_vs_Uniform"] = int(y - team_sum(gp, teams, jn, "UNIFORM", "yield"))
                if pol in ("UNIFORM", "FEWEST"):
                    yr = team_sum(gp, teams, jn, pol, "yield", ref=True)
                    rec["reference_yield"] = int(yr); rec["reference_gain"] = int(yr - y)
            tab[PAPER_NAME[pol]] = rec
        out[{"sf": "same_family_judge", "cf": "cross_family_judge"}[jn]] = tab
    return out


def summarise_b(point, BS, keys, T):
    kix = {k: j for j, k in enumerate(keys)}
    out = {}
    for vk, pol, lab in (("sf50", "UNIFORM", "Uniform, same-family judge >= 50 (default)"),
                         ("sf50", "ROTATION", "Rotation, same-family judge >= 50 (descriptive)"),
                         ("and70", "UNIFORM", "Uniform, both judges >= 70")):
        y = point[f"B|{vk}|{pol}|yield"]; sh = point[f"B|{vk}|{pol}|shipped"]; sp = point[f"B|{vk}|{pol}|spent"]
        rec = {"label": lab, "yield": int(y), "wrong": int(sh - y), "shipped": int(sh),
               "precision": round(y / sh, 4) if sh else None, "coverage": round(sh / T, 4), "spent": int(sp)}
        if BS is not None:
            yb = BS[:, kix[f"B|{vk}|{pol}|yield"]]; sb = BS[:, kix[f"B|{vk}|{pol}|shipped"]]
            with np.errstate(invalid="ignore", divide="ignore"):
                rec["yield_ci"] = ci(yb); rec["precision_ci"] = ci(yb / sb)
        out[f"{vk}_{pol}"] = rec
    u, a, r = out["sf50_UNIFORM"], out["and70_UNIFORM"], out["sf50_ROTATION"]
    dl = {"both70_minus_default_Uniform": {
        "delta_correct": a["yield"] - u["yield"], "delta_wrong": a["wrong"] - u["wrong"],
        "delta_precision": (round(a["precision"] - u["precision"], 4)
                            if a["precision"] is not None and u["precision"] is not None else None),
        "delta_spent": a["spent"] - u["spent"]},
        "Rotation_minus_Uniform_default": {"delta_correct": r["yield"] - u["yield"]}}
    if BS is not None:
        g = lambda k: BS[:, kix[k]]
        yu, su = g("B|sf50|UNIFORM|yield"), g("B|sf50|UNIFORM|shipped")
        ya, sa = g("B|and70|UNIFORM|yield"), g("B|and70|UNIFORM|shipped")
        yr = g("B|sf50|ROTATION|yield")
        with np.errstate(invalid="ignore", divide="ignore"):
            dp = ya / sa - yu / su
        e = dl["both70_minus_default_Uniform"]
        e["delta_correct_ci"] = ci(ya - yu); e["delta_correct_p"] = pval(ya - yu)
        e["delta_wrong_ci"] = ci((sa - ya) - (su - yu)); e["delta_wrong_p"] = pval((sa - ya) - (su - yu))
        e["delta_precision_ci"] = ci(dp); e["delta_spent_ci"] = ci(g("B|and70|UNIFORM|spent") - g("B|sf50|UNIFORM|spent"))
        e["boot_draws_without_shipment"] = int(((sa == 0) | (su == 0)).sum())
        dl["Rotation_minus_Uniform_default"]["delta_correct_ci"] = ci(yr - yu)
    out["deltas"] = dl
    return out


def verdict(point_delta, ci_, ref_sign):
    """Pre-specified replication classes relative to the main-log sign ref_sign (+1 or -1)."""
    if point_delta == 0:
        return "zero point estimate (neither same nor opposite sign)"
    same = np.sign(point_delta) == ref_sign
    excl = ci_[0] > 0 or ci_[1] < 0
    if same and excl:
        return "same sign, CI excludes zero (replicated)"
    if same:
        return "same sign, CI includes zero"
    return "opposite sign" + (", CI excludes zero" if excl else ", CI includes zero")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, choices=list(LOGS))
    ap.add_argument("--n-boot", type=int, default=T16.N_BOOT)
    ap.add_argument("--no-boot", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    rows, pub, info = load(args.log)
    d, A = prepare(rows, pub)
    nA, T, N = d["C"].shape
    agents = d["agents"]
    print(f"[{time.time()-t0:6.1f}s] {args.log}: agents {agents}, tasks {T}, clusters {len(d['repos'])}, "
          f"attempts/pair {N}", flush=True)
    full = np.arange(T)
    point = compute(d, A, full)
    keys = sorted(point)
    R = {"log": args.log, "files": {k: v for k, v in LOGS[args.log].items()}, "data_info": info,
         "settings": {"agents": agents, "tasks": T, "pairs": nA * T, "clusters": len(d["repos"]),
                      "cluster_unit": "problem" if args.log == "aime" else "repository",
                      "panel_A_budget_per_team": B_PER_PAIR * T, "panel_A_budget_total": B_PER_PAIR * T * nA,
                      "panel_B_budget": B_PER_PAIR * nA * T, "panel_B_budget_per_task": B_PER_PAIR * nA,
                      "cap_logged": K, "boot_seed": BOOT_SEED,
                      "n_boot": 0 if args.no_boot else args.n_boot}}
    BS = None
    if not args.no_boot:
        rng = np.random.default_rng(BOOT_SEED)
        nc = len(d["repos"])
        picks = rng.integers(0, nc, size=(args.n_boot, nc))
        step = 40 if T <= 200 else 8
        chunks = [picks[i:i + step] for i in range(0, args.n_boot, step)]
        data = {"d": {k: d[k] for k in ("C", "A", "q", "r_hat", "r_true", "tasks", "pubidx")},
                "A": A, "keys": keys}
        with mp.get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(data,)) as pool:
            parts = pool.map(boot_worker, chunks)
        BS = np.concatenate(parts)
        np.save(os.path.join(HERE, f"boot_{args.log}.npy"), BS)
        print(f"[{time.time()-t0:6.1f}s] bootstrap done ({args.n_boot} draws)", flush=True)
    R["panel_A"] = summarise(point, BS, keys, list(range(nA)), nA * T)
    R["panel_A_per_agent"] = {agents[i]: summarise(point, None, keys, [i], T) for i in range(nA)}
    if args.log == "aime":
        ix = {a: i for i, a in enumerate(agents)}
        R["panel_A_independent_m1_m3"] = summarise(point, BS, keys, [ix["m1"], ix["m3"]], 2 * T)
        R["panel_A_history_m2_m4"] = summarise(point, BS, keys, [ix["m2"], ix["m4"]], 2 * T)
    R["panel_B"] = summarise_b(point, BS, keys, T)
    R["runtime_s"] = round(time.time() - t0, 1)
    out = os.path.join(HERE, f"results_{args.log}.json")
    with open(out, "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    a = R["panel_A"]["same_family_judge"]; b = R["panel_B"]
    print(f"[{time.time()-t0:6.1f}s] panel A (same-family): " +
          ", ".join(f"{k} {v['yield']}" + (f" ({v['delta_vs_Uniform']:+d} {v.get('delta_vs_Uniform_ci')})"
                                           if 'delta_vs_Uniform' in v else '') for k, v in a.items()), flush=True)
    print(f"           panel B: Uniform {b['sf50_UNIFORM']['yield']} (wrong {b['sf50_UNIFORM']['wrong']}), "
          f"Rotation {b['sf50_ROTATION']['yield']}, both>=70 {b['and70_UNIFORM']['yield']} "
          f"(wrong {b['and70_UNIFORM']['wrong']}); wrote {out}", flush=True)


if __name__ == "__main__":
    main()
