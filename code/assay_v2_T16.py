#!/usr/bin/env python3
"""T16 -- allocation replay (E3) without look-ahead, fully specified.

REDFLAGS M7 / ledger P1-c.  Read-only use of the production code
(code/assay_pipeline.py, code/assay_metrics.py) and of results_e11FI/.
Writes only results_v2/T16/{result.json,summary.md}.

Run from the project root:
    python3 code/assay_v2_T16.py                 # full run (validation + all variants)
    python3 code/assay_v2_T16.py --summary-only  # rebuild summary.md from result.json
If a COMPLETE result.json already exists the script verifies its deterministic
point estimates instead of recomputing; pass --force to recompute everything.

Designs (per check v; primary v4, headline v5, brief v1/v2):
  PROD      production E3 design, logged attempt order (M.e3_replay), budgets 1,2,3,5
            policies UNIFORM, ADAPTIVE, INDEX_q, INDEX_r, ORACLE_r (exact production
            formulas) + FEWEST (fewest-attempts-first = round robin without cap,
            spends the whole budget, no ranking) + ONLINE_PM / ONLINE_UCB (label-free
            online index, prior Beta(q_other*m0,(1-q_other)*m0), m0=10, updated with
            the team's own observed rejects) + INDEX_selfLA (diagnostic look-ahead:
            q from the team's own 10 replayed attempts).
  ORDER     PROD averaged over N_PERM seeded within-pair permutations of attempt order.
  DISJ      disjoint-attempt variant: estimate on attempts 1-5, replay 6-10 (cap 5)
            and the swapped fold; budgets 1,2,3; fold-averaged.
  POOL      pooled team: one budget B*408 over all 408 (agent, task) pairs;
            INDEX_r with global vs per-agent (eta, alpha), cross-fitted by repository.
Bootstrap: repository (30 clusters) resampling with replacement, N_BOOT resamples,
common random numbers across designs/checks/policies, percentile 95% CIs.
"""
import argparse
import copy
import hashlib
import heapq
import inspect
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402

CONFIG = "configs/production/e11FI.yaml"
STORED_E3 = "results_e11FI/e3.json"
VERIFIERS = ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes", "v2_schema"]
PRIMARY = "v4_judge_same_family"
K = 10
LADDER = (1, 2, 3, 5)
DISJ_LADDER = (1, 2, 3)
PRIMARY_B = 3
M0 = 10          # prior pseudo-count, online index (production design)
M0_DISJ = 5      # prior pseudo-count, online index in the disjoint variant (= #estimation attempts)
N_BOOT = 4000
BOOT_SEED = 16
N_PERM = 200
PERM_SEED = 1600
N_PERTURB = 20
VAL_SEED = 7     # production bootstrap seed (configs/production/e11FI.yaml analysis.bootstrap.seed)
VAL_BOOT = 300   # production resample count at B = 3 (min(10000, 300))

PROD_POL = ("UNIFORM", "ADAPTIVE", "INDEX_q", "INDEX_r", "ORACLE_r", "FEWEST",
            "ONLINE_PM", "ONLINE_UCB", "INDEX_selfLA")
PROD_ORIG = ("UNIFORM", "ADAPTIVE", "INDEX_q", "INDEX_r", "ORACLE_r")
DISJ_POL = ("UNIFORM", "ADAPTIVE", "INDEX_own", "INDEX_oth", "INDEX_all4", "ORACLE_r",
            "FEWEST", "ONLINE_own")
POOL_POL = ("UNIFORM", "INDEX_q", "INDEX_r_global", "INDEX_r_agent", "ORACLE_r", "FEWEST")
STATS = ("yield", "shipped", "truncated", "spent", "unserved")

D = None  # worker-global data


# ----------------------------------------------------------------------------- data
def sha256(path):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load():
    cfg = P.load_config(CONFIG)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    return cfg, rows, pub


def build_data(cfg, rows, pub):
    """Arrays from the production helpers (P._e3_team_arrays etc.)."""
    agents, tasks, _ = P._e3_pairs(rows)
    repos = sorted({pub[t] for t in tasks})
    pubidx = np.array([repos.index(pub[t]) for t in tasks])
    d = {"agents": agents, "tasks": tasks, "repos": repos, "pubidx": pubidx,
         "C": None, "A": {}, "q": {}, "r_hat": {}, "r_true": {}, "eta_g": {}, "alp_g": {},
         "eta_a": {}, "alp_a": {}, "n_none": {}}
    for v in VERIFIERS:
        _, _, C, A = P._e3_team_arrays(rows, v, K)
        rate = P._e3_crossfit_rates(C, A, agents, tasks, pub)
        Cm = np.array([[C[(a, t)] for t in tasks] for a in agents])
        Am = np.array([[A[(a, t)] for t in tasks] for a in agents])
        if d["C"] is None:
            d["C"] = Cm
        assert np.array_equal(d["C"], Cm)
        d["A"][v] = Am
        qs, rh, rt = [], [], []
        for a in agents:
            q, r_hat, r_true = P._e3_index_scores(a, tasks, C, A, rate, pub, agents)
            qs.append(q); rh.append(r_hat); rt.append(r_true)
        d["q"][v] = np.array(qs); d["r_hat"][v] = np.array(rh); d["r_true"][v] = np.array(rt)
        d["eta_g"][v] = np.array([rate[pub[t]][0] for t in tasks])
        d["alp_g"][v] = np.array([rate[pub[t]][1] for t in tasks])
        # per-agent (eta_a, alpha_a), cross-fitted by repository (task's repository held out)
        ea = np.zeros((len(agents), len(tasks))); aa_ = np.zeros_like(ea)
        for R in range(len(repos)):
            keep = pubidx != R
            for i in range(len(agents)):
                cc = Cm[i, keep].ravel(); ac = Am[i, keep].ravel()
                ea[i, pubidx == R] = ac[cc].mean(); aa_[i, pubidx == R] = ac[~cc].mean()
        d["eta_a"][v] = ea; d["alp_a"][v] = aa_
        d["n_none"][v] = int(sum(1 for r in rows if r["verifiers"].get(v) is None))
    return d


def boot_index(d, pick):
    groups = defaultdict(list)
    for i in range(len(d["tasks"])):
        groups[d["pubidx"][i]].append(i)
    return np.array([i for kk in pick for i in groups[kk]], int)


# ----------------------------------------------------------------------------- replays
def rep(cor, acc, order, caps, mode, budget, cap):
    r = M.e3_replay(cor, acc, order, caps, mode, budget, cap)
    return (r["yield"], r["shipped"], r["truncated"], r["spent"], int((r["used"] == 0).sum()))


def online(cor, acc, prior, budget, cap, rule, m0):
    """Label-free online index. Re-rank after every attempt.

    Open task t with u_t own observed rejects has posterior Beta(q_t m0, (1-q_t) m0 + u_t),
    mean q_t m0 / (m0 + u_t).  PM serves the highest posterior mean; UCB adds
    sqrt(2 ln t / n_t), t = attempts spent so far + 1, n_t = m0 + u_t (pseudo-counts
    included).  Ties: fewest attempts used, then task position.  Same semantics as
    M.e3_replay: one attempt costs 1, attempts start while spent < budget, a task that
    exhausts its `cap` logged attempts without an accept is TRUNCATED (removed).
    """
    T = len(cor)
    accl = acc.tolist(); corl = cor.tolist()
    a0 = [float(p) * m0 for p in prior]
    used = [0] * T
    spent = y = shipped = trunc = 0
    if rule == "PM":
        heap = [(-round(a0[t] / m0, 12), 0, t) for t in range(T)]
        heapq.heapify(heap)
        while spent < budget and heap:
            _, _, t = heapq.heappop(heap)
            j = used[t]; used[t] += 1; spent += 1
            if accl[t][j]:
                shipped += 1; y += int(corl[t][j])
            elif used[t] >= cap:
                trunc += 1
            else:
                heapq.heappush(heap, (-round(a0[t] / (m0 + used[t]), 12), used[t], t))
    elif rule == "UCB":
        a0v = np.array(a0); u = np.zeros(T); alive = np.ones(T, bool)
        while spent < budget and alive.any():
            n = m0 + u
            s = a0v / n + np.sqrt(2.0 * math.log(spent + 1) / n)
            s = np.round(np.where(alive, s, -np.inf), 12)
            cand = np.flatnonzero(s == s.max())
            t = int(cand[np.argmin(u[cand])]) if len(cand) > 1 else int(cand[0])
            j = used[t]; used[t] += 1; u[t] += 1; spent += 1
            if accl[t][j]:
                shipped += 1; y += int(corl[t][j]); alive[t] = False
            elif used[t] >= cap:
                trunc += 1; alive[t] = False
    elif rule == "FEWEST":
        alive = [True] * T
        while spent < budget and any(alive):
            t = min((used[i], i) for i in range(T) if alive[i])[1]
            j = used[t]; used[t] += 1; spent += 1
            if accl[t][j]:
                shipped += 1; y += int(corl[t][j]); alive[t] = False
            elif used[t] >= cap:
                trunc += 1; alive[t] = False
    else:
        raise ValueError(rule)
    return (y, shipped, trunc, spent, sum(1 for x in used if x == 0))


def prod_team(cor, acc, q, r_hat, r_true, B, pols=PROD_POL):
    """Production run_team (assay_pipeline.stage_e3) + extra policies."""
    T = len(cor); budget = B * T; inf = np.full(T, np.inf)
    k = max(1, B)
    w = 1.0 / np.maximum(q, 0.02)
    ad = np.maximum(1, np.floor(B * T * w / w.sum()))
    out = {}
    for n in pols:
        if n == "UNIFORM":
            out[n] = rep(cor, acc, np.arange(T), np.full(T, float(k)), "roundrobin", budget, K)
        elif n == "ADAPTIVE":
            out[n] = rep(cor, acc, np.arange(T), ad, "roundrobin", budget, K)
        elif n == "INDEX_q":
            out[n] = rep(cor, acc, np.argsort(-q, kind="stable"), inf, "priority", budget, K)
        elif n == "INDEX_r":
            out[n] = rep(cor, acc, P._index_r_order(r_hat, q), inf, "priority", budget, K)
        elif n == "ORACLE_r":
            out[n] = rep(cor, acc, np.argsort(-r_true, kind="stable"), inf, "priority", budget, K)
        elif n == "FEWEST":
            out[n] = rep(cor, acc, np.arange(T), inf, "roundrobin", budget, K)
        elif n == "ONLINE_PM":
            out[n] = online(cor, acc, q, budget, K, "PM", M0)
        elif n == "ONLINE_UCB":
            out[n] = online(cor, acc, q, budget, K, "UCB", M0)
        elif n == "INDEX_selfLA":
            out[n] = rep(cor, acc, np.argsort(-acc.mean(1), kind="stable"), inf, "priority", budget, K)
    return out


def prod_all(d, v, idx, C=None, A=None, ladder=LADDER, pols=PROD_POL):
    """Summed over the four teams: array (len(ladder), len(pols), len(STATS))."""
    C = d["C"] if C is None else C
    A = d["A"][v] if A is None else A
    out = np.zeros((len(ladder), len(pols), len(STATS)))
    for i in range(len(d["agents"])):
        cor, acc = C[i][idx], A[i][idx]
        q, rh, rt = d["q"][v][i][idx], d["r_hat"][v][i][idx], d["r_true"][v][i][idx]
        for bi, B in enumerate(ladder):
            res = prod_team(cor, acc, q, rh, rt, B, pols)
            for pi, n in enumerate(pols):
                out[bi, pi] += res[n]
    return out


def disj_team(cor10, acc10, accO10, fold, B):
    est = slice(0, 5) if fold == 0 else slice(5, 10)
    rp = slice(5, 10) if fold == 0 else slice(0, 5)
    q_own = acc10[:, est].mean(1)
    q_oth = accO10[:, :, est].mean(2).mean(0)
    q_all = (q_own + 3 * q_oth) / 4.0
    cor = cor10[:, rp]; acc = acc10[:, rp]; cap = 5
    r_true = (acc & cor).mean(1)
    T = len(cor); budget = B * T; inf = np.full(T, np.inf)
    w = 1.0 / np.maximum(q_own, 0.02)
    ad = np.maximum(1, np.floor(B * T * w / w.sum()))
    return {
        "UNIFORM": rep(cor, acc, np.arange(T), np.full(T, float(B)), "roundrobin", budget, cap),
        "ADAPTIVE": rep(cor, acc, np.arange(T), ad, "roundrobin", budget, cap),
        "INDEX_own": rep(cor, acc, np.argsort(-q_own, kind="stable"), inf, "priority", budget, cap),
        "INDEX_oth": rep(cor, acc, np.argsort(-q_oth, kind="stable"), inf, "priority", budget, cap),
        "INDEX_all4": rep(cor, acc, np.argsort(-q_all, kind="stable"), inf, "priority", budget, cap),
        "ORACLE_r": rep(cor, acc, np.argsort(-r_true, kind="stable"), inf, "priority", budget, cap),
        "FEWEST": rep(cor, acc, np.arange(T), inf, "roundrobin", budget, cap),
        "ONLINE_own": online(cor, acc, q_own, budget, cap, "PM", M0_DISJ),
    }


def disj_all(d, v, idx, C=None, A=None):
    """(len(DISJ_LADDER), 2 folds, len(DISJ_POL), len(STATS)), summed over teams."""
    C = d["C"] if C is None else C
    A = d["A"][v] if A is None else A
    nA = len(d["agents"])
    out = np.zeros((len(DISJ_LADDER), 2, len(DISJ_POL), len(STATS)))
    for i in range(nA):
        others = [o for o in range(nA) if o != i]
        cor10, acc10 = C[i][idx], A[i][idx]
        accO = A[others][:, idx]
        for bi, B in enumerate(DISJ_LADDER):
            for f in (0, 1):
                res = disj_team(cor10, acc10, accO, f, B)
                for pi, n in enumerate(DISJ_POL):
                    out[bi, f, pi] += res[n]
    return out


def pool_scores(d, v):
    """Per-pair (agent, task) q, r_hat global, r_hat per-agent, oracle r."""
    A = d["A"][v]; nA = A.shape[0]
    q = d["q"][v]; r_g = d["r_hat"][v]; r_true = d["r_true"][v]
    ea, al = d["eta_a"][v], d["alp_a"][v]
    qa = A.mean(2)  # (agents, tasks) each agent's own accept rate (used only for OTHER agents)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_each = np.clip(np.where(ea > al, (qa - al) / (ea - al), 0.0), 0, 1)
    r_a = np.zeros_like(q)
    for i in range(nA):
        others = [o for o in range(nA) if o != i]
        r_a[i] = p_each[others].mean(0) * ea[i]
    return q, r_g, r_a, r_true


def pool_all(d, v, idx, sc=None):
    """One team of all pairs of the (resampled) task list; task-major pair order."""
    q, r_g, r_a, r_true = pool_scores(d, v) if sc is None else sc
    nA = len(d["agents"])
    def tm(x):  # (agents, tasks[, K]) -> task-major pairs
        x = x[:, idx]
        return np.swapaxes(x, 0, 1).reshape((-1,) + x.shape[2:])
    cor, acc = tm(d["C"]), tm(d["A"][v])
    qq, rg, ra, rt = tm(q), tm(r_g), tm(r_a), tm(r_true)
    T = len(cor); inf = np.full(T, np.inf)
    out = np.zeros((len(LADDER), len(POOL_POL), len(STATS)))
    for bi, B in enumerate(LADDER):
        budget = B * T
        res = {
            "UNIFORM": rep(cor, acc, np.arange(T), np.full(T, float(B)), "roundrobin", budget, K),
            "INDEX_q": rep(cor, acc, np.argsort(-qq, kind="stable"), inf, "priority", budget, K),
            "INDEX_r_global": rep(cor, acc, P._index_r_order(rg, qq), inf, "priority", budget, K),
            "INDEX_r_agent": rep(cor, acc, P._index_r_order(ra, qq), inf, "priority", budget, K),
            "ORACLE_r": rep(cor, acc, np.argsort(-rt, kind="stable"), inf, "priority", budget, K),
            "FEWEST": rep(cor, acc, np.arange(T), inf, "roundrobin", budget, K),
        }
        for pi, n in enumerate(POOL_POL):
            out[bi, pi] = res[n]
    assert nA * len(idx) == T
    return out


# ----------------------------------------------------------------------------- workers
def _init(data):
    global D
    D = data


def boot_worker(picks):
    out = {"prod": {}, "disj": {}, "pool": {}}
    idxs = [boot_index(D, p) for p in picks]
    for v in VERIFIERS:
        sc = pool_scores(D, v)
        out["prod"][v] = np.array([prod_all(D, v, ix) for ix in idxs])
        out["disj"][v] = np.array([disj_all(D, v, ix) for ix in idxs])
        out["pool"][v] = np.array([pool_all(D, v, ix, sc) for ix in idxs])
    return out


def permute(d, s):
    rng = np.random.default_rng([PERM_SEED, int(s)])
    perm = np.argsort(rng.random(d["C"].shape), axis=2)
    Cp = np.take_along_axis(d["C"], perm, 2)
    Ap = {v: np.take_along_axis(d["A"][v], perm, 2) for v in VERIFIERS}
    return Cp, Ap


def perm_worker(seeds):
    out = {"prod": {v: [] for v in VERIFIERS}, "disj": {v: [] for v in VERIFIERS}}
    idx = np.arange(len(D["tasks"]))
    for s in seeds:
        Cp, Ap = permute(D, s)
        for v in VERIFIERS:
            out["prod"][v].append(prod_all(D, v, idx, Cp, Ap[v]))
            out["disj"][v].append(disj_all(D, v, idx, Cp, Ap[v]))
    return {k: {v: np.array(x) for v, x in dd.items()} for k, dd in out.items()}


def validate_production_worker(_):
    """Re-run the production stage_e3 for the four checks and compare with stored e3.json."""
    cfg, rows, pub = load()
    cfg2 = copy.deepcopy(cfg)
    cfg2["verifiers"]["enabled"] = list(VERIFIERS)
    t0 = time.time()
    new = P.stage_e3(cfg2, rows, pub)
    stored = json.load(open(os.path.join(ROOT, STORED_E3)))
    mism = []

    def cmp(a, b, path):
        if isinstance(a, dict):
            if set(a) != set(b):
                mism.append(f"{path}: keys {sorted(set(a) ^ set(b))}")
            for kk in set(a) & set(b):
                cmp(a[kk], b[kk], f"{path}/{kk}")
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                mism.append(f"{path}: len"); return
            for i, (x, y) in enumerate(zip(a, b)):
                cmp(x, y, f"{path}[{i}]")
        elif isinstance(a, float) or isinstance(b, float):
            if not (abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
                    or (math.isnan(float(a)) and math.isnan(float(b)))):
                mism.append(f"{path}: {a} vs {b}")
        elif a != b:
            mism.append(f"{path}: {a} vs {b}")

    for v in VERIFIERS:
        cmp(json.loads(json.dumps(new[v], default=float)), stored[v], v)
        cmp(json.loads(json.dumps(new["usd_budget"][v], default=float)), stored["usd_budget"][v], "usd/" + v)
    return {"stage_e3_rerun_equals_stored": not mism, "mismatches": mism[:20],
            "checks": list(VERIFIERS), "compared": "all budgets 1,2,3,5; attempt and USD ladders; "
            "yield, shipped, truncated, tasks, precision, coverage, truncation_rate, delta_yield, "
            "delta_yield_ci, delta_yield_p", "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- helpers
def find_line(relpath, needle, after=None):
    """First line containing `needle` (after the first line containing `after`, if given)."""
    seen = after is None
    with open(os.path.join(ROOT, relpath)) as fh:
        for i, ln in enumerate(fh, 1):
            if not seen:
                seen = after in ln
                continue
            if needle in ln:
                return i
    return None


def table(arr, pols, tasks):
    """arr (len(pols), STATS) -> dict with derived rates."""
    out = {}
    for pi, n in enumerate(pols):
        y, sh, tr, sp, un = (float(x) for x in arr[pi])
        out[n] = {"yield": y, "shipped": sh, "truncated": tr, "spent": sp, "unserved": un,
                  "tasks": tasks,
                  "precision": round(y / sh, 3) if sh else None,
                  "coverage": round(sh / tasks, 3), "truncation_rate": round(tr / tasks, 2)}
    return out


def intify(x):
    return int(x) if float(x).is_integer() else float(x)


def ci_of(xs):
    xs = np.asarray(xs, float)
    return [float(np.quantile(xs, .025)), float(np.quantile(xs, .975))]


def pval(xs):
    xs = np.asarray(xs, float)
    return float(min(1.0, 2 * min((xs <= 0).mean(), (xs >= 0).mean())))


def attach_boot(tab, point_y, boot_y, pols, refs=("UNIFORM", "FEWEST")):
    """point_y: {pol: yield}; boot_y: (n_boot, len(pols)) yields."""
    for pi, n in enumerate(pols):
        tab[n]["yield_ci"] = ci_of(boot_y[:, pi])
        for ref in refs:
            if ref not in pols or ref == n:
                continue
            ri = pols.index(ref)
            dx = boot_y[:, pi] - boot_y[:, ri]
            tab[n][f"delta_vs_{ref}"] = intify(point_y[n] - point_y[ref])
            tab[n][f"delta_vs_{ref}_ci"] = ci_of(dx)
            tab[n][f"delta_vs_{ref}_p"] = pval(dx)
    return tab


def save(res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "result.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, os.path.join(out_dir, "result.json"))


# ----------------------------------------------------------------------------- stages
def own_validation(d, stored):
    """My replica (same helpers + M.e3_replay) vs stored e3.json, incl. 300-resample CIs, seed 7."""
    out = {"point": {}, "ci": {}, "ok": True}
    idx = np.arange(len(d["tasks"]))
    for v in ("v4_judge_same_family", "v5_judge_cross_family", "v1_executes", "v2_schema"):
        arr = prod_all(d, v, idx, pols=PROD_ORIG)
        ok = True
        for bi, B in enumerate(LADDER):
            for pi, n in enumerate(PROD_ORIG):
                s = stored[v][str(B)][n]
                mine = dict(zip(STATS, arr[bi, pi]))
                ok &= (mine["yield"] == s["yield"] and mine["shipped"] == s["shipped"]
                       and mine["truncated"] == s["truncated"])
        out["point"][v] = ok
        out["ok"] &= ok
    for v in ("v4_judge_same_family", "v5_judge_cross_family"):
        rng = np.random.default_rng(VAL_SEED)
        draws = []
        for _ in range(VAL_BOOT):
            pick = rng.integers(0, len(d["repos"]), len(d["repos"]))
            a = prod_all(d, v, boot_index(d, pick), ladder=(PRIMARY_B,), pols=PROD_ORIG)
            draws.append(a[0, :, 0])
        draws = np.array(draws)
        rec = {}
        for pi, n in enumerate(PROD_ORIG[1:], 1):
            dx = draws[:, pi] - draws[:, 0]
            mine = ci_of(dx); s = stored[v][str(PRIMARY_B)][n]["delta_yield_ci"]
            same = all(abs(x - y) < 1e-9 for x, y in zip(mine, s)) and \
                abs(pval(dx) - stored[v][str(PRIMARY_B)][n]["delta_yield_p"]) < 1e-12
            rec[n] = {"mine": mine, "stored": s, "equal": same}
            out["ok"] &= same
        out["ci"][v] = rec
    return out


def documentation(d, cfg, rows, pub):
    doc = {}
    pp, mp_ = "code/assay_pipeline.py", "code/assay_metrics.py"
    doc["line_refs"] = {
        "q_hat_other_agents": [pp, find_line(pp, "q = np.array([np.mean([A[(o, t)].mean() for o in agents if o != a])")],
        "index_scores_called_in_run_team": [pp, find_line(pp, "q, r_hat, r_true = _e3_index_scores(a, task_list")],
        "p_hat_r_hat": [pp, find_line(pp, "p_hat = np.clip(np.where(eta > alp")],
        "crossfit_rates_use_gold_all_agents_other_repos": [pp, find_line(pp, "rate[P] = (aa[cc].mean(), aa[~cc].mean())")],
        "logged_order_first_K_attempts": [pp, find_line(pp, "recs = [by[(a, t)][j] for j in sorted(by[(a, t)])[:K]]")],
        "none_bits_replayed_as_reject": [pp, find_line(pp, "bits = [bool(b) if b is not None else False for b in bits]")],
        "adaptive_weights": [pp, find_line(pp, "w = 1.0 / np.maximum(q, 0.02)")],
        "adaptive_caps": [pp, find_line(pp, "ad = np.maximum(1, np.floor(B * T * w / w.sum()))")],
        "uniform_call": [pp, find_line(pp, '"UNIFORM": e3_replay(cor, acc, np.arange(T), np.full(T, float(k))')],
        "index_q_call": [pp, find_line(pp, '"INDEX_q": e3_replay(cor, acc, np.argsort(-q, kind="stable")')],
        "index_r_tiebreak": [pp, find_line(pp, "return np.lexsort((-np.asarray(q), -np.asarray(r_hat)))")],
        "bootstrap_300": [pp, find_line(pp, 'for _ in range(min(bs["resamples"], 300)):')],
        "e3_replay_def": [mp_, find_line(mp_, "def e3_replay(")],
        "replay_cap_clip": [mp_, find_line(mp_, "lim = np.minimum(np.asarray(caps, float), cap)", "def e3_replay(")],
        "priority_loop": [mp_, find_line(mp_, "while spent < budget and not closed[t] and used[t] < lim[t]:", "def e3_replay(")],
        "priority_truncation": [mp_, find_line(mp_, "if not closed[t] and used[t] >= cap and caps[t] > cap:", "def e3_replay(")],
        "priority_budget_break": [mp_, find_line(mp_, "if spent >= budget:", "def e3_replay(")],
        "roundrobin_loop": [mp_, find_line(mp_, "while spent < budget and progress:", "def e3_replay(")],
        "roundrobin_truncation": [mp_, find_line(mp_, "wanted_more = (~closed) & (used >= cap) & (np.asarray(caps, float) > cap)", "def e3_replay(")],
    }
    # policy_replay_orderings: grep code/*.py and configs
    hits = []
    for folder in ("code", "configs/production"):
        for fn in sorted(os.listdir(os.path.join(ROOT, folder))):
            if not (fn.endswith(".py") or fn.endswith(".yaml")):
                continue
            with open(os.path.join(ROOT, folder, fn), errors="ignore") as fh:
                for i, ln in enumerate(fh, 1):
                    if "replay_orderings" in ln and fn != os.path.basename(__file__):
                        hits.append(f"{folder}/{fn}:{i}")
    doc["policy_replay_orderings_grep"] = {
        "hits": hits, "hits_in_python": [h for h in hits if h.endswith(".py") or ".py:" in h],
        "config_value": cfg["analysis"].get("policy_replay_orderings"),
        "conclusion": "set in configs only; no .py file in code/ reads it -> E3 replays ONE ordering "
                      "(the logged attempt order, first K=10 attempts sorted by attempt index)"}
    doc["none_bits_replayed_as_reject"] = d["n_none"]

    # q-hat perturbation test
    agents, tasks = d["agents"], d["tasks"]
    rng = np.random.default_rng(160)
    pert = {}
    for v in VERIFIERS:
        _, _, C, A = P._e3_team_arrays(rows, v, K)
        rate = P._e3_crossfit_rates(C, A, agents, tasks, pub)
        n_q_same = n_tot = n_r_changed = 0
        max_dy_r = {1: 0, 3: 0}
        same_repo_rhat_unchanged = True
        inf = np.full(len(tasks), np.inf)
        for a in agents:
            q0, r0, _ = P._e3_index_scores(a, tasks, C, A, rate, pub, agents)
            o_q0 = np.argsort(-q0, kind="stable"); o_r0 = P._index_r_order(r0, q0)
            ai = agents.index(a)
            cor = d["C"][ai]; acc = d["A"][v][ai]
            y0 = {B: rep(cor, acc, o_r0, inf, "priority", B * len(tasks), K)[0] for B in (1, 3)}
            for kind in range(N_PERTURB):
                A2 = dict(A)
                for t in tasks:
                    if kind == 0:
                        A2[(a, t)] = ~A[(a, t)]
                    elif kind == 1:
                        A2[(a, t)] = np.ones(K, bool)
                    elif kind == 2:
                        A2[(a, t)] = np.zeros(K, bool)
                    else:
                        A2[(a, t)] = rng.random(K) < rng.random()
                q2, _, _ = P._e3_index_scores(a, tasks, C, A2, rate, pub, agents)
                n_q_same += int(np.array_equal(np.argsort(-q2, kind="stable"), o_q0) and np.array_equal(q2, q0))
                n_tot += 1
                # INDEX_r: cross-fitted rates are pooled over all agents incl. the team
                rate2 = P._e3_crossfit_rates(C, A2, agents, tasks, pub)
                q3, r3, _ = P._e3_index_scores(a, tasks, C, A2, rate2, pub, agents)
                o_r3 = P._index_r_order(r3, q3)
                if not np.array_equal(o_r3, o_r0):
                    n_r_changed += 1
                    for B in (1, 3):
                        y3 = rep(cor, acc, o_r3, inf, "priority", B * len(tasks), K)[0]
                        max_dy_r[B] = max(max_dy_r[B], abs(y3 - y0[B]))
            # repository-local perturbation: team a's bits on ONE repository -> r_hat of that repository's tasks unchanged
            for R in d["repos"][:10]:
                A2 = dict(A)
                for t in tasks:
                    if pub[t] == R:
                        A2[(a, t)] = ~A[(a, t)]
                rate2 = P._e3_crossfit_rates(C, A2, agents, tasks, pub)
                _, r3, _ = P._e3_index_scores(a, tasks, C, A2, rate2, pub, agents)
                m = np.array([pub[t] == R for t in tasks])
                same_repo_rhat_unchanged &= bool(np.array_equal(r3[m], r0[m]))
        pert[v] = {"perturbations": n_tot, "q_hat_and_INDEX_q_order_unchanged": n_q_same,
                   "INDEX_r_order_changed_via_crossfit_rates": n_r_changed,
                   "INDEX_r_max_abs_team_yield_change_B1": int(max_dy_r[1]),
                   "INDEX_r_max_abs_team_yield_change_B3": int(max_dy_r[3]),
                   "r_hat_of_perturbed_repository_unchanged": same_repo_rhat_unchanged}
    doc["perturbation_test"] = {
        "design": f"per check and team: {N_PERTURB} perturbations of ALL the team's own accept bits "
                  "(flip all, all accept, all reject, 17 random); recompute q_hat with P._e3_index_scores",
        "results": pert}
    # ADAPTIVE caps at B = 3 (v4, logged data)
    v = PRIMARY; caps_info = {}
    for i, a in enumerate(agents):
        q = d["q"][v][i]; T = len(q); w = 1.0 / np.maximum(q, 0.02)
        ad = np.maximum(1, np.floor(3 * T * w / w.sum()))
        caps_info[a] = {"cap_1": int((ad == 1).sum()), "cap_2_to_10": int(((ad > 1) & (ad <= 10)).sum()),
                        "cap_gt_10": int((ad > 10).sum()), "sum_caps": int(ad.sum()), "budget": 3 * T,
                        "q_hat_zero": int((q == 0).sum())}
    doc["adaptive_caps_v4_B3"] = caps_info
    doc["text"] = {
        "q_hat": "q_hat(a,t) = mean over the three other agents o != a of the mean of o's K=10 logged "
                 "accept bits on task t (P._e3_index_scores). The replayed team's own bits never enter q_hat "
                 "(perturbation test). INDEX_r additionally uses (eta, alpha) cross-fitted by repository from "
                 "GOLD labels and accept bits of ALL four agents (the team included) on the other 29 repositories; "
                 "the task's own repository is held out, so a task's own attempts never enter its r_hat, but the "
                 "team's attempts on other repositories do. ORACLE_r uses the team's own gold (ceiling).",
        "truncation": "M.e3_replay: a task is TRUNCATED when it is not closed, has used all K=10 logged "
                      "attempts, and its policy cap exceeds 10 (caps = inf for INDEX/ORACLE, the ADAPTIVE cap "
                      "when it is > 10). Priority mode: serve task to closure or 10 attempts, then move to the next "
                      "task in the order; the attempts spent on a truncated task are spent; the unspent budget "
                      "flows to later tasks; the loop stops when the budget is exhausted (tasks later in the order "
                      "are never served). Round robin: tasks drop out of the cycle at closure or min(cap,10); budget "
                      "flows to the remaining open tasks; if every task is closed or at its cap the remaining budget "
                      "is left unspent (UNIFORM with cap B and budget B*T never exhausts its budget).",
        "ordering": "Each (agent, task) sequence is replayed in logged attempt order (attempt index 1..10); "
                    "analysis.policy_replay_orderings = 20 is not read by any code (grep).",
        "adaptive": "ADAPTIVE: w_t = 1/max(q_hat_t, 0.02); cap_t = max(1, floor(B*T*w_t / sum_s w_s)); caps are "
                    "clipped to K=10 by the replay; round robin in task-id order over open tasks below their cap; "
                    "budget B*T. It gives MORE attempts to tasks the other agents rarely close (cap ~ 1/q, the "
                    "expected geometric waiting time), so low-q tasks absorb budget and truncate, easy tasks get 1.",
    }
    return doc


def point_estimates(d):
    idx = np.arange(len(d["tasks"]))
    res = {"prod": {}, "disj": {}, "pool": {}}
    for v in VERIFIERS:
        res["prod"][v] = prod_all(d, v, idx)
        res["disj"][v] = disj_all(d, v, idx)
        res["pool"][v] = pool_all(d, v, idx)
    return res


def check_fewest_equivalence(d):
    """Online engine 'FEWEST' must equal M.e3_replay round robin without cap (sanity of the engine)."""
    ok = True
    rng = np.random.default_rng(3)
    for v in VERIFIERS:
        for i in range(len(d["agents"])):
            for B in LADDER:
                for _ in range(3):
                    idx = rng.integers(0, len(d["tasks"]), len(d["tasks"]))
                    cor, acc = d["C"][i][idx], d["A"][v][i][idx]
                    a = online(cor, acc, np.zeros(len(idx)), B * len(idx), K, "FEWEST", M0)
                    b = rep(cor, acc, np.arange(len(idx)), np.full(len(idx), np.inf), "roundrobin", B * len(idx), K)
                    ok &= tuple(a) == tuple(b)
    return ok


def assemble(d, pe, boot, perm, n_boot, n_perm):
    """Tables for all designs/checks/budgets."""
    nT = len(d["tasks"]); nA = len(d["agents"])
    out = {"PROD_logged_order": {}, "ORDER_averaged": {}, "DISJ": {}, "POOL": {}}
    yi = STATS.index("yield")
    for v in VERIFIERS:
        # PROD
        tv = {}
        for bi, B in enumerate(LADDER):
            tab = table(pe["prod"][v][bi], PROD_POL, nA * nT)
            if boot is not None:
                attach_boot(tab, {n: tab[n]["yield"] for n in PROD_POL}, boot["prod"][v][:, bi, :, yi], PROD_POL)
            for n in tab:
                for kk in ("yield", "shipped", "truncated", "spent", "unserved"):
                    tab[n][kk] = intify(tab[n][kk])
            tv[str(B)] = tab
        out["PROD_logged_order"][v] = tv
        # ORDER
        if perm is not None:
            pv = perm["prod"][v]  # (n_perm, L, pols, stats)
            tv = {}
            for bi, B in enumerate(LADDER):
                rec = {}
                for pi, n in enumerate(PROD_POL):
                    ys = pv[:, bi, pi, yi]; u = pv[:, bi, 0, yi]; fw = pv[:, bi, PROD_POL.index("FEWEST"), yi]
                    logged = pe["prod"][v][bi, pi, yi]
                    rec[n] = {"mean_yield": round(float(ys.mean()), 1), "order_sd": round(float(ys.std(ddof=1)), 2),
                              "min": int(ys.min()), "max": int(ys.max()), "logged_order_yield": int(logged),
                              "logged_percentile": round(float((ys < logged).mean() + 0.5 * (ys == logged).mean()), 3),
                              "mean_precision": round(float((pv[:, bi, pi, 0] / pv[:, bi, pi, 1]).mean()), 3),
                              "mean_coverage": round(float(pv[:, bi, pi, 1].mean() / (nA * nT)), 3),
                              "mean_truncation": round(float(pv[:, bi, pi, 2].mean() / (nA * nT)), 2),
                              "mean_delta_vs_UNIFORM": round(float((ys - u).mean()), 1),
                              "sd_delta_vs_UNIFORM": round(float((ys - u).std(ddof=1)), 2),
                              "share_orders_delta_vs_UNIFORM_gt0": round(float((ys - u > 0).mean()), 3),
                              "mean_delta_vs_FEWEST": round(float((ys - fw).mean()), 1),
                              "sd_delta_vs_FEWEST": round(float((ys - fw).std(ddof=1)), 2)}
                tv[str(B)] = rec
            # disjoint under random 5/5 splits (first 5 permuted attempts = random estimation fold)
            dv = perm["disj"][v]  # (n_perm, L, 2, pols, stats)
            dsplit = {}
            for bi, B in enumerate(DISJ_LADDER):
                rec = {}
                ym = dv[:, bi, :, :, yi].mean(1)  # fold mean (n_perm, pols)
                for pi, n in enumerate(DISJ_POL):
                    rec[n] = {"mean_yield": round(float(ym[:, pi].mean()), 1),
                              "split_sd": round(float(ym[:, pi].std(ddof=1)), 2),
                              "mean_delta_vs_UNIFORM": round(float((ym[:, pi] - ym[:, 0]).mean()), 1),
                              "sd_delta_vs_UNIFORM": round(float((ym[:, pi] - ym[:, 0]).std(ddof=1)), 2),
                              "share_splits_delta_vs_UNIFORM_gt0": round(float((ym[:, pi] - ym[:, 0] > 0).mean()), 3)}
                dsplit[str(B)] = rec
            out["ORDER_averaged"][v] = {"prod": tv, "disj_random_splits": dsplit, "n_orders": n_perm}
        # DISJ
        tv = {}
        for bi, B in enumerate(DISJ_LADDER):
            arr = pe["disj"][v][bi]  # (2, pols, stats)
            tab = table(arr.sum(0), DISJ_POL, 2 * nA * nT)  # rates over both folds
            for pi, n in enumerate(DISJ_POL):
                tab[n]["yield"] = float(arr[:, pi, yi].mean())
                tab[n]["yield_fold1_est1to5_replay6to10"] = int(arr[0, pi, yi])
                tab[n]["yield_fold2_est6to10_replay1to5"] = int(arr[1, pi, yi])
                tab[n]["shipped"] = float(arr[:, pi, 1].mean()); tab[n]["truncated"] = float(arr[:, pi, 2].mean())
                tab[n]["spent"] = float(arr[:, pi, 3].mean()); tab[n]["unserved"] = float(arr[:, pi, 4].mean())
                tab[n]["tasks"] = nA * nT
            if boot is not None:
                by = boot["disj"][v][:, bi, :, :, yi].mean(1)
                attach_boot(tab, {n: tab[n]["yield"] for n in DISJ_POL}, by, DISJ_POL)
            tv[str(B)] = tab
        out["DISJ"][v] = tv
        # POOL
        tv = {}
        for bi, B in enumerate(LADDER):
            tab = table(pe["pool"][v][bi], POOL_POL, nA * nT)
            if boot is not None:
                attach_boot(tab, {n: tab[n]["yield"] for n in POOL_POL}, boot["pool"][v][:, bi, :, yi], POOL_POL)
            for n in tab:
                for kk in ("yield", "shipped", "truncated", "spent", "unserved"):
                    tab[n][kk] = intify(tab[n][kk])
            tv[str(B)] = tab
        out["POOL"][v] = tv
    return out


def _g1(rec):
    return {"delta_vs_UNIFORM": rec["delta_vs_UNIFORM"], "ci": rec["delta_vs_UNIFORM_ci"],
            "beats_UNIFORM": rec["delta_vs_UNIFORM_ci"][0] > 0,
            "delta_vs_FEWEST": rec.get("delta_vs_FEWEST"), "ci_vs_FEWEST": rec.get("delta_vs_FEWEST_ci"),
            "beats_FEWEST": (rec.get("delta_vs_FEWEST_ci") or [0])[0] > 0,
            "spent": rec.get("spent")}


def decision(tables, v=PRIMARY):
    B = str(PRIMARY_B)
    pr = tables["PROD_logged_order"][v]; dj = tables["DISJ"][v]; po = tables["POOL"][v]
    if "delta_vs_UNIFORM_ci" not in pr[B]["INDEX_q"]:
        return {"status": "no bootstrap"}
    nT = pr[B]["UNIFORM"]["tasks"]
    g = {"DISJ_INDEX_own": _g1(dj[B]["INDEX_own"]), "DISJ_INDEX_oth": _g1(dj[B]["INDEX_oth"]),
         "DISJ_ONLINE_own": _g1(dj[B]["ONLINE_own"]), "ONLINE_PM": _g1(pr[B]["ONLINE_PM"]),
         "ONLINE_UCB": _g1(pr[B]["ONLINE_UCB"]), "PROD_INDEX_q": _g1(pr[B]["INDEX_q"]),
         "POOL_INDEX_q": _g1(po[B]["INDEX_q"]), "POOL_INDEX_r_agent": _g1(po[B]["INDEX_r_agent"])}
    disj_pass = g["DISJ_INDEX_own"]["beats_UNIFORM"]
    onl_pass = g["ONLINE_PM"]["beats_UNIFORM"]
    disj_binding = dj[B]["INDEX_own"]["spent"] >= PRIMARY_B * nT - 1e-9
    # does the RANKING add anything beyond spending the budget (FEWEST = same spend, no ranking)?
    rank = {f"PROD_INDEX_q_B{b}": _g1(pr[str(b)]["INDEX_q"]) for b in LADDER}
    rank.update({f"ONLINE_PM_B{b}": _g1(pr[str(b)]["ONLINE_PM"]) for b in LADDER})
    rank.update({f"DISJ_INDEX_own_B{b}": _g1(dj[str(b)]["INDEX_own"]) for b in DISJ_LADDER})
    rank.update({f"DISJ_ONLINE_own_B{b}": _g1(dj[str(b)]["ONLINE_own"]) for b in DISJ_LADDER})
    rank_b3 = g["PROD_INDEX_q"]["beats_FEWEST"] or g["ONLINE_PM"]["beats_FEWEST"] or \
        (disj_binding and g["DISJ_INDEX_own"]["beats_FEWEST"])
    rank_any = sorted(k for k, r in rank.items() if r["beats_FEWEST"])
    fewest_pass = pr[B]["FEWEST"]["delta_vs_UNIFORM_ci"][0] > 0
    if disj_pass and onl_pass:
        verdict = "KEEP the INDEX > UNIFORM comparison with the new numbers"
    elif disj_pass or onl_pass:
        verdict = "KEEP, PROVISIONAL (only one of the two no-look-ahead variants clears UNIFORM)"
    else:
        verdict = "WITHDRAW / PROVISIONAL (no look-ahead-free variant clears UNIFORM)"
    if (disj_pass or onl_pass) and not rank_b3:
        verdict += ("; but REWORD what it shows: at B = 3 the gain is spending the budget UNIFORM leaves "
                    "idle (FEWEST, no ranking, gets the same), not the q-hat ranking")
    return {"check": v, "budget_per_task": PRIMARY_B, "gate": g,
            "disjoint_INDEX_beats_UNIFORM": disj_pass, "online_index_beats_UNIFORM": onl_pass,
            "disjoint_budget_binding_at_B3": bool(disj_binding),
            "FEWEST_beats_UNIFORM_B3": bool(fewest_pass),
            "ranking_beats_spend_matched_FEWEST_B3": bool(rank_b3),
            "ranking_vs_FEWEST_all_budgets": rank, "ranking_beats_FEWEST_where": rank_any,
            "verdict": verdict}


# ----------------------------------------------------------------------------- summary
def fmt_ci(ci, nd=0):
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def fmt_d(rec, ref="UNIFORM"):
    if f"delta_vs_{ref}_ci" not in rec:
        return "--"
    dd = float(rec[f"delta_vs_{ref}"]); ci = rec[f"delta_vs_{ref}_ci"]
    nd = 0 if all(float(x).is_integer() for x in (dd, *ci)) else 1
    z = lambda x: 0.0 if abs(x) < 0.05 and nd == 1 or (nd == 0 and x == 0) else x
    return f"{z(dd):+.{nd}f} [{z(ci[0]):.{nd}f}, {z(ci[1]):.{nd}f}]"


def write_summary(res, out_dir):
    T = res["tables"]; v4 = PRIMARY; v5 = "v5_judge_cross_family"
    val = res["validation"]; doc = res["documentation"]; dec = res.get("decision", {})
    nb = res["settings"]["n_boot"]; npm = res["settings"]["n_perm"]
    P3 = T["PROD_logged_order"][v4]["3"]; D3 = T["DISJ"][v4]["3"]; O3 = T["POOL"][v4]["3"]
    D1 = T["DISJ"][v4]["1"]; P1 = T["PROD_logged_order"][v4]["1"]
    oa = T["ORDER_averaged"][v4]["prod"]["3"] if T.get("ORDER_averaged") else None
    oad = f"{oa['INDEX_q']['mean_delta_vs_FEWEST']:+.1f} (SD {oa['INDEX_q']['sd_delta_vs_FEWEST']})" if oa else "n/a"
    L = []
    L.append("# T16: E3 allocation replay without look-ahead (REDFLAGS M7 / ledger P1-c)\n")
    L.append("**What / how.** All replays use the production helpers (`P._e3_*`, `M.e3_replay`). "
             "**PROD** is the production design (per-agent team, budget B x 102, stop on accept, logged order), plus "
             "**FEWEST** (round robin with no cap: label-free, no ranking, spends the whole budget), **ONLINE_PM/UCB** "
             "(prior Beta(10 q_other, 10(1 - q_other)), updated by the team's own rejects) and INDEX_selfLA (diagnostic "
             f"*with* look-ahead). **ORDER** averages PROD over {npm} seeded within-pair permutations. **DISJ** takes a "
             "label-free q-hat from own attempts 1-5, replays 6-10 (cap 5), then swaps and averages. **POOL** is one budget "
             "of B x 408 over all pairs, with global or per-agent (eta, alpha), both cross-fitted by repository. "
             f"CIs: percentile 95%, {nb} repository-cluster resamples (seed {BOOT_SEED}), the same draws everywhere. "
             f"**Command:** `python3 code/assay_v2_T16.py` ({res.get('runtime_min', '?')} min on {res['settings']['workers']} "
             "processes; if a complete result.json exists it only re-verifies, `--force` recomputes).\n")
    ve = val.get("production_rerun", {}); orc = val["own_replica"]["ci"]
    L.append(f"**Validation.** Re-running `P.stage_e3` for v1/v2/v4/v5 reproduces `results_e11FI/e3.json` exactly: every "
             f"budget, the attempt and USD ladders, and the 300-resample seed-7 CIs "
             f"(**{ve.get('stage_e3_rerun_equals_stored')}**). My replica matches too (**{bool(val['own_replica']['ok'])}**): "
             f"v4 INDEX +11 {fmt_ci(orc[v4]['INDEX_q']['mine'])}, ORACLE +13 {fmt_ci(orc[v4]['ORACLE_r']['mine'])}, "
             f"ADAPTIVE -15 {fmt_ci(orc[v4]['ADAPTIVE']['mine'], 1)}; v5 INDEX_r +18 {fmt_ci(orc[v5]['INDEX_r']['mine'])}.\n")
    lr = doc["line_refs"]; pts = doc["perturbation_test"]["results"]
    nsame = sum(r["q_hat_and_INDEX_q_order_unchanged"] for r in pts.values()); ntot = sum(r["perturbations"] for r in pts.values())
    L.append("**Mechanics (from the code).**\n")
    L.append(f"- **q-hat** is the mean of the three *other* agents' accept rates (`assay_pipeline.py:{lr['q_hat_other_agents'][1]}`). "
             f"Overwriting all of a team's own accept bits left q-hat and the INDEX_q order unchanged in {nsame}/{ntot} "
             "perturbations, so there is no look-ahead. "
             f"INDEX_r's (eta, alpha) (`:{lr['crossfit_rates_use_gold_all_agents_other_repos'][1]}`) pool gold labels and accepts of "
             "all four agents on the other 29 repositories. Own bits can therefore reorder INDEX_r (max team-yield change "
             f"{max(r['INDEX_r_max_abs_team_yield_change_B1'] for r in pts.values())} at B = 1, "
             f"{max(r['INDEX_r_max_abs_team_yield_change_B3'] for r in pts.values())} at B = 3), but never through the task's own repository.")
    L.append(f"- **Truncated** means not closed after all 10 logged attempts while the cap is above 10 "
             f"(`assay_metrics.py:{lr['priority_truncation'][1]},{lr['roundrobin_truncation'][1]}`). "
             f"Priority mode then moves on and the leftover budget flows to later tasks; tasks late in the order go unserved "
             f"once it runs out (`:{lr['priority_budget_break'][1]}`). Round robin stops when every task is closed or at its cap, "
             f"so UNIFORM (cap B) leaves budget idle: v4 B = 3 spends {P3['UNIFORM']['spent']} of 1,224 attempts.")
    L.append(f"- **One ordering**, the logged attempt order (`assay_pipeline.py:{lr['logged_order_first_K_attempts'][1]}`). "
             f"`policy_replay_orderings: 20` appears in {len(doc['policy_replay_orderings_grep']['hits'])} configs and "
             f"{len(doc['policy_replay_orderings_grep']['hits_in_python'])} code files, so it is unused.")
    L.append(f"- **ADAPTIVE** (`assay_pipeline.py:{lr['adaptive_weights'][1]}-{lr['adaptive_caps'][1]}`): cap_t = max(1, floor(B T w_t / sum w)) "
             "with w_t = 1/max(q-hat_t, 0.02), run round robin; the replay clips caps at 10. Most attempts go to the tasks the "
             "other agents rarely close (v4, B = 3: ~78 tasks per team get cap 1, 9-12 get caps above 10), which is why it loses.\n")

    def row(name, rec):
        y = rec["yield"]; ys = f"{y:.1f}" if isinstance(y, float) and not float(y).is_integer() else f"{int(y)}"
        return (f"| {name} | {ys} | {rec['precision']:.3f} | {rec['coverage']:.3f} | {rec['truncation_rate']:.2f} | "
                f"{rec['spent']:.0f} | {fmt_d(rec)} | {fmt_d(rec, 'FEWEST')} |")
    L.append("**Table 1. v4, B = 3.** Yield = correct shipments over 408 pairs; spent = attempts used, of 1,224.\n")
    L.append("| policy | yield | prec. | cov. | trunc. | spent | vs UNIFORM | vs FEWEST |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, lab in (("UNIFORM", "PROD UNIFORM"), ("ADAPTIVE", "PROD ADAPTIVE"), ("INDEX_q", "PROD INDEX_q (= INDEX_r)"),
                   ("ORACLE_r", "PROD ORACLE_r"), ("FEWEST", "PROD FEWEST"), ("ONLINE_PM", "PROD ONLINE_PM (UCB same yield)"),
                   ("INDEX_selfLA", "PROD INDEX_selfLA (look-ahead)")):
        L.append(row(lab, P3[n]))
    L.append(row("DISJ UNIFORM", D3["UNIFORM"]))
    L.append(row("DISJ INDEX_own (= all priority rules)", D3["INDEX_own"]))
    L.append(row("POOL INDEX_q (= INDEX_r global = per-agent)", O3["INDEX_r_agent"]))
    L.append("")
    L.append("**Table 2. v4 ladder: Delta vs UNIFORM / Delta vs FEWEST [95% CI].** At B = 1, FEWEST equals UNIFORM. At B = 5, "
             "every PROD priority rule equals FEWEST.\n")
    L.append("| B | PROD INDEX_q | ONLINE_PM | FEWEST vs U | DISJ INDEX_own | DISJ INDEX_oth |")
    L.append("|---|---|---|---|---|---|")
    for B in LADDER:
        p = T["PROD_logged_order"][v4][str(B)]; d_ = T["DISJ"][v4].get(str(B))
        L.append(f"| {B} | {fmt_d(p['INDEX_q'])} / {fmt_d(p['INDEX_q'], 'FEWEST')} | {fmt_d(p['ONLINE_PM'])} / "
                 f"{fmt_d(p['ONLINE_PM'], 'FEWEST')} | {fmt_d(p['FEWEST'])} | "
                 + (f"{fmt_d(d_['INDEX_own'])} / {fmt_d(d_['INDEX_own'], 'FEWEST')} | {fmt_d(d_['INDEX_oth'])} / "
                    f"{fmt_d(d_['INDEX_oth'], 'FEWEST')} |" if d_ else "n/a | n/a |"))
    L.append("")
    if oa:
        L.append(f"**Order averaging (v4, B = 3, {npm} orders), mean yield (SD):** "
                 + ", ".join(f"{n} {oa[n]['mean_yield']} ({oa[n]['order_sd']})" for n in
                             ("UNIFORM", "ADAPTIVE", "INDEX_q", "FEWEST", "ONLINE_PM", "ORACLE_r"))
                 + f". INDEX_q beats UNIFORM by {oa['INDEX_q']['mean_delta_vs_UNIFORM']:+.1f} (SD {oa['INDEX_q']['sd_delta_vs_UNIFORM']}; "
                 f"positive in {oa['INDEX_q']['share_orders_delta_vs_UNIFORM_gt0']:.0%} of orders); versus FEWEST it is {oad}. "
                 f"The logged order is typical: INDEX_q sits at percentile {oa['INDEX_q']['logged_percentile']:.2f}.\n")
    L.append("**Other checks, B = 3 (Delta [95% CI]).** Under v1 and v2, INDEX, ORACLE and FEWEST coincide.\n")
    L.append("| check | INDEX_q vs U | FEWEST vs U | INDEX_q vs FEWEST (order-avg) | ONLINE_PM vs U | DISJ INDEX_own vs U |")
    L.append("|---|---|---|---|---|---|")
    for v in (v5, "v1_executes", "v2_schema"):
        p = T["PROD_logged_order"][v]["3"]; d_ = T["DISJ"][v]["3"]; o = T["ORDER_averaged"][v]["prod"]["3"] if oa else None
        L.append(f"| {v.split('_')[0]} | {fmt_d(p['INDEX_q'])} | {fmt_d(p['FEWEST'])} | {fmt_d(p['INDEX_q'], 'FEWEST')} "
                 f"({o['INDEX_q']['mean_delta_vs_FEWEST']:+.1f}) | {fmt_d(p['ONLINE_PM'])} | {fmt_d(d_['INDEX_own'])} |")
    L.append("")
    if dec and "gate" in dec:
        L.append(f"**Decision gate (v4, B = 3).** Without look-ahead, INDEX still beats UNIFORM: disjoint INDEX_own "
                 f"{fmt_d(D3['INDEX_own'])} and online ONLINE_PM {fmt_d(P3['ONLINE_PM'])}; under v5, "
                 f"{fmt_d(T['DISJ'][v5]['3']['INDEX_own'])} and {fmt_d(T['PROD_logged_order'][v5]['3']['ONLINE_PM'])}. "
                 f"**Verdict: {dec['verdict']}.**\n")
        L.append(f"- UNIFORM uses {P3['UNIFORM']['spent']} of 1,224 attempts. FEWEST gets {fmt_d(P3['FEWEST'])}; "
                 f"INDEX_q adds {fmt_d(P3['INDEX_q'], 'FEWEST')} on top (order-averaged {oad}).")
        if not dec.get("disjoint_budget_binding_at_B3", True):
            L.append(f"- In DISJ at B = 3 the budget does not bind ({D3['INDEX_own']['spent']:.0f} of 1,224 attempts spent), "
                     "so every priority rule equals FEWEST.")
        L.append(f"- Ranking pays only under a tight budget with the team's own early accept rate as the index: DISJ B = 1 "
                 f"INDEX_own {fmt_d(D1['INDEX_own'])}, ONLINE_own {fmt_d(D1['ONLINE_own'])}. The other agents' rates do not "
                 f"help at B = 1 (PROD INDEX_q {fmt_d(P1['INDEX_q'])}; DISJ INDEX_oth {fmt_d(D1['INDEX_oth'])}).")
        L.append("- Per-agent (eta, alpha) change nothing at B >= 2: the budget reaches the r-hat = 0 tail, where ties fall "
                 "back to q-hat.")
        L.append(f"- Suggested wording: *serving tasks to closure instead of capping at B adds {fmt_d(P3['INDEX_q'])} correct "
                 f"shipments at B = 3; a label-free fewest-attempts-first rule adds {fmt_d(P3['FEWEST'])}; the q-hat ranking "
                 f"adds {fmt_d(P3['INDEX_q'], 'FEWEST')} (n.s.).*\n")
    L.append("**Caveats.** " + res.get("caveats", ""))
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


CAVEATS = ("(1) The finite log censors priority policies (16-17% of pairs truncated at v4, B = 3), so their yields are "
           "lower bounds. (2) Side information is free: q_other uses the other agents' 30 attempts on the task, and DISJ's "
           "estimation fold is not charged to the budget. Neither is look-ahead, but a deployed team would pay for both. With "
           "an exchangeable prior and only rejects observable, the online index is exactly FEWEST. (3) The bootstrap conditions "
           "on q-hat and the cross-fitted (eta, alpha), as production does. (4) DISJ replays 5 attempts, so its levels are not "
           "comparable to PROD. (5) m0 = 10 and the UCB constant were fixed in advance. (6) Many cells; the CIs are per "
           "comparison and unadjusted. (7) Unreadable judge replies (1 under v4, 3 under v5) are replayed as rejects, as in "
           "production.")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_v2", "T16"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--skip-production-rerun", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    out_dir = args.out
    rpath = os.path.join(out_dir, "result.json")
    if args.summary_only:
        res = json.load(open(rpath)); res["caveats"] = CAVEATS
        if res.get("status") == "complete":
            res["decision"] = decision(res["tables"])
            res["decision_v5"] = decision(res["tables"], "v5_judge_cross_family")
            save(res, out_dir)
        write_summary(res, out_dir); print("summary written"); return

    t0 = time.time()
    cfg, rows, pub = load()
    d = build_data(cfg, rows, pub)
    stored = json.load(open(os.path.join(ROOT, STORED_E3)))

    if os.path.exists(rpath) and not args.force:
        old = json.load(open(rpath))
        if old.get("status") == "complete":
            print("complete result.json found -> verifying deterministic point estimates (use --force to recompute)")
            pe = point_estimates(d)
            new = assemble(d, pe, None, None, 0, 0)
            bad = []
            for des in ("PROD_logged_order", "DISJ", "POOL"):
                for v in VERIFIERS:
                    for B, tab in new[des][v].items():
                        for n, rec in tab.items():
                            for kk in ("yield", "shipped", "truncated", "spent"):
                                if abs(float(rec[kk]) - float(old["tables"][des][v][B][n][kk])) > 1e-9:
                                    bad.append(f"{des}/{v}/{B}/{n}/{kk}")
            ov = own_validation(d, stored)
            print("own replica vs stored e3.json:", ov["ok"])
            print("point estimates match existing result.json:", not bad, bad[:10])
            return

    res = {"task": "T16", "status": "partial", "command": "python3 code/assay_v2_T16.py",
           "settings": {"n_boot": args.n_boot, "boot_seed": BOOT_SEED, "n_perm": args.n_perm, "perm_seed": PERM_SEED,
                        "workers": args.workers, "ladder": list(LADDER), "disj_ladder": list(DISJ_LADDER),
                        "primary_budget": PRIMARY_B, "m0": M0, "m0_disj": M0_DISJ, "checks": VERIFIERS,
                        "primary_check": PRIMARY, "cluster_unit": "repository (30)",
                        "ci": "percentile 2.5/97.5; p = 2*min(P(d<=0), P(d>=0)) as in production"},
           "provenance": {"attempts_sha256": sha256("results_e11FI/attempts.jsonl"), "e3_sha256": sha256(STORED_E3),
                          "assay_pipeline_sha256": sha256("code/assay_pipeline.py"),
                          "assay_metrics_sha256": sha256("code/assay_metrics.py"), "config": CONFIG},
           "policies": {
               "PROD": {"UNIFORM": "cap B, round robin (production)", "ADAPTIVE": "production caps ~1/q_other, round robin",
                        "INDEX_q": "descending q_other, priority (production)", "INDEX_r": "production r_hat, ties on q",
                        "ORACLE_r": "descending true p*eta (gold; ceiling)",
                        "FEWEST": "fewest attempts first = round robin without cap (label-free, no ranking)",
                        "ONLINE_PM": f"online posterior mean, prior Beta(q_other*{M0}, (1-q_other)*{M0}) + own rejects",
                        "ONLINE_UCB": "ONLINE_PM + sqrt(2 ln t / n_t), t = spent+1, n_t = m0 + own attempts",
                        "INDEX_selfLA": "DIAGNOSTIC look-ahead: descending own 10-attempt accept rate (the replayed bits)"},
               "DISJ": {"UNIFORM": "cap B (cap 5 log)", "ADAPTIVE": "caps ~1/q_own (estimation fold)",
                        "INDEX_own": "descending q_own = team's own accept rate on the estimation fold (label-free)",
                        "INDEX_oth": "descending q of the other 3 agents restricted to the estimation fold",
                        "INDEX_all4": "descending mean of own + others, estimation fold",
                        "ORACLE_r": "descending replay-fold mean(accept & correct)",
                        "FEWEST": "round robin without cap (cap 5 log)",
                        "ONLINE_own": f"online posterior mean, prior Beta(5 q_own, 5(1-q_own)) (= estimation-fold counts)"},
               "POOL": {"UNIFORM": "cap B over 408 pairs", "INDEX_q": "descending q_other over 408 pairs",
                        "INDEX_r_global": "production r_hat (global eta, alpha cross-fitted by repository)",
                        "INDEX_r_agent": "r = mean_{o!=a} clip((q_o - alpha_o)/(eta_o - alpha_o)) * eta_a, per-agent "
                                         "(eta, alpha) cross-fitted by repository; ties on q",
                        "ORACLE_r": "descending true p*eta", "FEWEST": "round robin without cap"},
               "pair_order_pooled": "task-major (task id, then agent)"},
           }
    pool = mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(d,))
    prod_job = None if args.skip_production_rerun else pool.apply_async(validate_production_worker, (0,))

    # ---- validation (own replica) + documentation + point estimates
    res["validation"] = {"own_replica": own_validation(d, stored), "fewest_engine_equivalence": check_fewest_equivalence(d)}
    print(f"[{time.time()-t0:.0f}s] own replica ok={res['validation']['own_replica']['ok']}", flush=True)
    if not res["validation"]["own_replica"]["ok"]:
        save(res, out_dir); pool.terminate()
        raise SystemExit("VALIDATION FAILED: own replica does not reproduce results_e11FI/e3.json")
    res["documentation"] = documentation(d, cfg, rows, pub)
    print(f"[{time.time()-t0:.0f}s] documentation done", flush=True)
    pe = point_estimates(d)
    res["tables"] = assemble(d, pe, None, None, 0, 0)
    save(res, out_dir)
    print(f"[{time.time()-t0:.0f}s] point estimates saved", flush=True)

    # ---- order permutations
    seeds = np.arange(args.n_perm)
    chunks = [seeds[i::args.workers * 2] for i in range(args.workers * 2)]
    chunks = [c for c in chunks if len(c)]
    parts = pool.map(perm_worker, chunks)
    perm = {k: {v: np.concatenate([p[k][v] for p in parts]) for v in VERIFIERS} for k in ("prod", "disj")}
    res["tables"] = assemble(d, pe, None, perm, 0, args.n_perm)
    save(res, out_dir)
    print(f"[{time.time()-t0:.0f}s] {args.n_perm} orders done", flush=True)

    # ---- bootstrap
    rng = np.random.default_rng(BOOT_SEED)
    picks = rng.integers(0, len(d["repos"]), size=(args.n_boot, len(d["repos"])))
    bchunks = [picks[i:i + 25] for i in range(0, args.n_boot, 25)]
    bparts = []
    for i, part in enumerate(pool.imap(boot_worker, bchunks)):
        bparts.append(part)
        if (i + 1) % 10 == 0:
            print(f"[{time.time()-t0:.0f}s] bootstrap {min((i+1)*25, args.n_boot)}/{args.n_boot}", flush=True)
    boot = {k: {v: np.concatenate([p[k][v] for p in bparts]) for v in VERIFIERS} for k in ("prod", "disj", "pool")}
    res["tables"] = assemble(d, pe, boot, perm, args.n_boot, args.n_perm)
    if prod_job is not None:
        res["validation"]["production_rerun"] = prod_job.get()
        print(f"[{time.time()-t0:.0f}s] production stage_e3 rerun equal={res['validation']['production_rerun']['stage_e3_rerun_equals_stored']}", flush=True)
    pool.close(); pool.join()
    res["decision"] = decision(res["tables"])
    res["decision_v5"] = decision(res["tables"], "v5_judge_cross_family")
    res["runtime_min"] = round((time.time() - t0) / 60, 1)
    res["caveats"] = CAVEATS
    res["status"] = "complete"
    save(res, out_dir)
    write_summary(res, out_dir)
    print(f"[{time.time()-t0:.0f}s] done: {res['decision'].get('verdict')}", flush=True)


if __name__ == "__main__":
    main()
