#!/usr/bin/env python3
"""
assay_v2_T33.py -- T33: shared-task team replay (Table 3B of the paper).

    python3 code/assay_v2_T33.py            # from the supplement root

The four agents form ONE team with ONE budget over the 102 tasks. A policy repeatedly
picks an open task and an agent; the agent's next LOGGED attempt on that task is
replayed and costs one attempt. An accept closes the task for the whole team: the
artifact ships once, the other agents stop working on it, and it is correct or not by
its gold label. Budget: 12 attempts per task (three per agent-task pair), 1,224 in all,
the Table 3 budget.

Policies
  UNIFORM   every agent-task unit capped at 3; tasks served in turn, one attempt per
            visit, the agents of a task taking turns (a1, a2, a3, a4, a1, ...).
  ROTATION  the same with the unit cap of the log (10).
  INDEX     label-free online index: unit (a, t) scores q_a m0 / (m0 + u_at), where q_a
            is agent a's accept rate under the verifier on the OTHER repositories and
            u_at its own rejections on t; the best open unit is served next. It never
            reads other agents' attempts on the same task (no look-ahead).
  ORACLE    tasks in descending max_a r_at (true per-pair yield rate), agents within a
            task in descending r_at, each task served to closure.
Each policy is also replayed with the reference bits (accept AND correct), rankings
unchanged, to count the correct shipments false accepts cost the team.

Validation (before anything new): with a single agent the engine must reproduce
T16's per-agent replays exactly (UNIFORM, FEWEST, ORACLE_r, and ONLINE_PM given T16's
prior), for both judges.

Reads results_e11FI/attempts.jsonl (configs/production/e11FI.yaml) through T16.build_data; writes
only results_v2/T33/{result.json, summary.md}. Labels: paper v3/v4 = data keys
v4_judge_same_family / v5_judge_cross_family.
"""
from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_v2_T14 as T14  # noqa: E402
import assay_v2_T16 as T16  # noqa: E402

OUT = os.path.join(ROOT, "results_v2", "T33")
VERIFIERS = ("v4_judge_same_family", "v5_judge_cross_family")
PAPER = {"v4_judge_same_family": "v3", "v5_judge_cross_family": "v4"}
POLS = ("UNIFORM", "ROTATION", "INDEX", "ORACLE")
PER_TASK = 12          # 3 attempts per agent-task pair x 4 agents
CAP = 10               # logged attempts per unit
K_UNIFORM = 3
M0 = 10                # prior pseudo-count, as T16's online index
WORKERS = 8
D = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- engine
def team_replay(C, A, budget, policy, prior=None, r_true=None, agent_order=None):
    """C, A: (n_agents, T, N) bool. Returns (yield, shipped, spent, tasks)."""
    nA, T, _ = C.shape
    Cl, Al = C.tolist(), A.tolist()
    used = [[0] * T for _ in range(nA)]
    closed = [False] * T
    spent = y = shipped = 0
    order_a = list(range(nA)) if agent_order is None else list(agent_order)

    def serve(a, t):
        nonlocal spent, y, shipped
        j = used[a][t]; used[a][t] += 1; spent += 1
        if Al[a][t][j]:
            closed[t] = True; shipped += 1; y += int(Cl[a][t][j])

    if policy in ("UNIFORM", "ROTATION"):
        cap = K_UNIFORM if policy == "UNIFORM" else CAP
        nxt = [0] * T                       # position in order_a of the agent to try next
        progress = True
        while spent < budget and progress:
            progress = False
            for t in range(T):
                if spent >= budget:
                    break
                if closed[t]:
                    continue
                for k in range(nA):         # next agent of this task with attempts left
                    a = order_a[(nxt[t] + k) % nA]
                    if used[a][t] < cap:
                        nxt[t] = (nxt[t] + k + 1) % nA
                        serve(a, t); progress = True
                        break
    elif policy == "INDEX":
        heap = []
        for t in range(T):
            for a in range(nA):
                heap.append((-round(prior[a][t], 12), 0, t, a))
        heapq.heapify(heap)
        tot = [0] * T
        while spent < budget and heap:
            _, _, t, a = heapq.heappop(heap)
            if closed[t] or used[a][t] >= CAP:
                continue
            serve(a, t); tot[t] += 1
            if not closed[t] and used[a][t] < CAP:
                heapq.heappush(heap, (-round(prior[a][t] * M0 / (M0 + used[a][t]), 12),
                                      tot[t], t, a))
    elif policy == "ORACLE":
        best = r_true.max(0)
        for t in np.argsort(-best, kind="stable"):
            for a in np.argsort(-r_true[:, t], kind="stable"):
                while spent < budget and not closed[t] and used[a][t] < CAP:
                    serve(int(a), int(t))
            if spent >= budget:
                break
    else:
        raise ValueError(policy)
    return y, shipped, spent, T


def single_agent_online(cor, acc, prior, budget):
    """The INDEX branch with one agent and a per-task prior: must equal T16.online PM."""
    nA_prior = np.asarray(prior, float)[None, :]
    y, sh, sp, _ = team_replay(cor[None], acc[None], budget, "INDEX", prior=nA_prior)
    return y, sh, sp


# ----------------------------------------------------------------------------- inputs
def index_prior(d, v, idx=None):
    """q_a on the other repositories: (n_agents, T) for the task index set idx."""
    A = d["A"][v]; nA, T, N = A.shape
    pub = d["pubidx"]
    pr = np.zeros((nA, T))
    for a in range(nA):
        for R in np.unique(pub):
            keep = pub != R
            pr[a, pub == R] = A[a, keep].mean()
    return pr if idx is None else pr[:, idx]


def run_all(d, v, idx, ref=False):
    C = d["C"][:, idx]; A = d["A"][v][:, idx]
    if ref:
        A = A & C
    T = len(idx); budget = PER_TASK * T
    pr = index_prior(d, v, idx)
    rt = d["r_true"][v][:, idx]
    return np.array([team_replay(C, A, budget, pol, prior=pr, r_true=rt)[:3] for pol in POLS], float)


def _init(data):
    global D
    D = data


def boot_worker(picks):
    out = {}
    for v in VERIFIERS:
        ver, refb = [], []
        for p in picks:
            ix = T16.boot_index(D, p)
            ver.append(run_all(D, v, ix)[:, 0]); refb.append(run_all(D, v, ix, ref=True)[:, 0])
        out[v] = (np.array(ver), np.array(refb))
    return out


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cfg = P.load_config(T16.CONFIG)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    d = T16.build_data(cfg, rows, pub)
    nA, T, N = d["C"].shape
    assert (nA, T, N) == (4, 102, 10)
    R = {"task": "T33 (shared-task team replay)",
         "command": "python3 code/assay_v2_T33.py", "status": "running", "labels": PAPER,
         "settings": {"budget": PER_TASK * T, "per_task": PER_TASK, "unit_cap": CAP,
                      "uniform_unit_cap": K_UNIFORM, "index_m0": M0,
                      "bootstrap": {"draws": T16.N_BOOT, "seed": T16.BOOT_SEED,
                                    "unit": "repository (30)"}},
         "inputs": {"log_sha256": sha256(cfg["logging"]["out"]),
                    "T16_code_sha256": sha256("code/assay_v2_T16.py"),
                    "assay_pipeline": sha256("code/assay_pipeline.py"),
                    "assay_metrics": sha256("code/assay_metrics.py")}}

    # ---------------------------------------------------------------- validation
    val = {"cases": 0}
    for v in VERIFIERS:
        for i in range(nA):
            cor, acc = d["C"][i], d["A"][v][i]; B = 3 * T; full = np.arange(T)
            one = lambda pol, **kw: team_replay(cor[None], acc[None], B, pol, **kw)[:3]
            ref_u = T16.rep(cor, acc, full, np.full(T, 3.0), "roundrobin", B, CAP)
            ref_f = T16.rep(cor, acc, full, np.full(T, np.inf), "roundrobin", B, CAP)
            ref_o = T16.rep(cor, acc, np.argsort(-d["r_true"][v][i], kind="stable"),
                            np.full(T, np.inf), "priority", B, CAP)
            got = {"UNIFORM": one("UNIFORM"), "ROTATION": one("ROTATION"),
                   "ORACLE": one("ORACLE", r_true=d["r_true"][v][i][None])}
            want = {"UNIFORM": (ref_u[0], ref_u[1], ref_u[3]), "ROTATION": (ref_f[0], ref_f[1], ref_f[3]),
                    "ORACLE": (ref_o[0], ref_o[1], ref_o[3])}
            for k in got:
                assert tuple(got[k]) == tuple(want[k]), (v, i, k, got[k], want[k])
            on = T16.online(cor, acc, d["q"][v][i], B, CAP, "PM", M0)
            assert single_agent_online(cor, acc, d["q"][v][i], B) == (on[0], on[1], on[3]), (v, i)
            val["cases"] += 4
    val["single_agent_engine_equals_T16"] = True
    R["validation"] = val
    print(f"[{time.time()-t0:5.0f}s] validation passed ({val['cases']} cases)", flush=True)

    # ---------------------------------------------------------------- point estimates
    full = np.arange(T)
    point = {v: (run_all(d, v, full), run_all(d, v, full, ref=True)) for v in VERIFIERS}

    # agent-order sensitivity of UNIFORM and ROTATION (all 24 orders)
    order = {}
    for v in VERIFIERS:
        C, A = d["C"], d["A"][v]
        ys = {pol: [team_replay(C, A, PER_TASK * T, pol, agent_order=o)[0]
                    for o in itertools.permutations(range(nA))] for pol in ("UNIFORM", "ROTATION")}
        order[v] = {pol: {"mean": float(np.mean(x)), "min": int(min(x)), "max": int(max(x))}
                    for pol, x in ys.items()}
    print(f"[{time.time()-t0:5.0f}s] point estimates done", flush=True)

    # ---------------------------------------------------------------- bootstrap
    rng = np.random.default_rng(T16.BOOT_SEED)
    picks = rng.integers(0, len(d["repos"]), size=(T16.N_BOOT, len(d["repos"])))
    chunks = [picks[i:i + 25] for i in range(0, T16.N_BOOT, 25)]
    with mp.get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(d,)) as pool:
        parts = pool.map(boot_worker, chunks)
    tables = {}
    for v in VERIFIERS:
        bv = np.concatenate([p[v][0] for p in parts]); br = np.concatenate([p[v][1] for p in parts])
        pv, pr = point[v]
        rows_v = {}
        for pi, pol in enumerate(POLS):
            y, sh, sp = pv[pi]; yr, shr, spr = pr[pi]
            r = {"yield": int(y), "shipped": int(sh), "spent": int(sp),
                 "precision": round(y / sh, 3) if sh else None, "coverage": round(sh / T, 3),
                 "yield_ci": T16.ci_of(bv[:, pi]),
                 "yield_reference": int(yr), "spent_reference": int(spr),
                 "lost_to_false_accepts": int(yr - y),
                 "lost_ci": T16.ci_of(br[:, pi] - bv[:, pi]), "lost_p": T16.pval(br[:, pi] - bv[:, pi])}
            if pol != "UNIFORM":
                dx = bv[:, pi] - bv[:, 0]
                r["delta_vs_UNIFORM"] = int(y - pv[0][0]); r["delta_vs_UNIFORM_ci"] = T16.ci_of(dx)
                r["delta_vs_UNIFORM_p"] = T16.pval(dx)
            if pol in ("INDEX", "ORACLE"):
                dx = bv[:, pi] - bv[:, 1]
                r["delta_vs_ROTATION"] = int(y - pv[1][0]); r["delta_vs_ROTATION_ci"] = T16.ci_of(dx)
            rows_v[pol] = r
        tables[v] = rows_v
    R["tables"] = tables
    R["agent_order_sensitivity"] = order
    R["status"] = "complete"
    R["runtime_s"] = round(time.time() - t0, 1)
    T14.save_json(R, os.path.join(OUT, "result.json"))
    L = ["# T33 summary (shared-task team replay, budget 1,224 over 102 tasks)", ""]
    for v in VERIFIERS:
        L.append(f"## {PAPER[v]} ({v})")
        for pol, r in tables[v].items():
            extra = f", vs Uniform {r['delta_vs_UNIFORM']:+d} {r['delta_vs_UNIFORM_ci']}" if "delta_vs_UNIFORM" in r else ""
            L.append(f"- {pol}: yield {r['yield']} {r['yield_ci']}, prec {r['precision']}, cov {r['coverage']}, "
                     f"spent {r['spent']}{extra}; reference {r['yield_reference']}, lost "
                     f"{r['lost_to_false_accepts']} {r['lost_ci']}")
        L.append(f"- agent order (24): {order[v]}")
        L.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print(f"[{time.time()-t0:5.0f}s] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
