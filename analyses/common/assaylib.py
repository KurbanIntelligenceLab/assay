"""Shared loaders and batched metric computations for the gold-label sensitivity
analysis (workstream ws1_labels). Reuses the authors' assay_metrics helpers
where they apply; batched re-implementations are checked against them in
sanity.py (bit-exact on the unflipped log).

Pair order and stratifier key (needed to reproduce the paper's strata, which
depend on tie-breaking): pairs are ordered agent-major then numeric task id,
and the leave-one-agent-out key is computed on all 408 pairs (the 4 pairs with
a null verdict still have gold labels) and then restricted to the 404 analysis
pairs. This is the only combination tried that reproduces every CONTEXT.md
stratum number (see probe_pair_order.py).
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "<repo_root>/code")
import assay_metrics as am  # noqa: E402

ROOT = "<repo_root>"
K = 10
N = 10
N_STRATA = 5
VKEYS = ["v1_executes", "v2_schema", "v4_judge_same_family",
         "v5_judge_cross_family", "v6_schema_or_cross"]
PAPER = {"v1_executes": "v1 execution", "v2_schema": "v2 schema",
         "v4_judge_same_family": "v3 same-family judge",
         "v5_judge_cross_family": "v4 cross-family judge",
         "v6_schema_or_cross": "v5 composite"}
VNAMES = [PAPER[v] for v in VKEYS]
JUDGES = [2, 3]  # indices into VKEYS of the two LLM judges
T1B_NAMES = ["DeepSeek solver / v3 same-family judge", "DeepSeek solver / v4 cross-family judge",
             "Claude solver / v3 same-family judge", "Claude solver / v4 cross-family judge"]
DROP = {("a1", "61"), ("a2", "66"), ("a2", "75"), ("a4", "32")}
REF_FAIL = {"11", "12", "15", "17", "30", "31", "44", "52", "70", "72", "74", "75", "97"}
ETAB = am._unbiased_E_table(N, K)  # E_hat(s) for s=0..N


def load(path=f"{ROOT}/results_e11FI/attempts.jsonl", order="agent_int"):
    rows = [json.loads(l) for l in open(path)]
    keys = sorted({(r["agent"], r["task"]) for r in rows},
                  key=(lambda k: (k[0], int(k[1]))) if order == "agent_int" else (lambda k: k))
    pos = {k: i for i, k in enumerate(keys)}
    P = len(keys)
    C = np.zeros((P, N), bool)
    A = np.zeros((len(VKEYS), P, N), bool)
    elig = np.zeros((P, N), bool)
    fig = np.zeros(P, bool)
    for r in rows:
        i, j = pos[(r["agent"], r["task"])], r["attempt"] - 1
        C[i, j] = r["correct"]
        for v, vk in enumerate(VKEYS):
            A[v, i, j] = bool(r["verifiers"][vk])
        elig[i, j] = bool(r["wrote_declared_output"])
        fig[i] = r["figure_task"]
    t2r = json.load(open(f"{ROOT}/data/task_to_publication.json"))
    agent = np.array([k[0] for k in keys])
    task = np.array([k[1] for k in keys])
    return dict(C=C, A=A, elig=elig, fig=fig, agent=agent, task=task,
                repo=np.array([t2r[t] for t in task]),
                ana=np.array([k not in DROP for k in keys]), pairs=keys)


# ---------------------------------------------------------------- helpers
def replay(acc):
    """acc (..., P, N) -> attempts consumed with stop-at-first-accept, cap K."""
    a = acc[..., :K]
    hit = a.any(-1)
    return np.where(hit, a.argmax(-1) + 1, K).astype(float)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def subset(D, mask):
    """Restrict a dataset dict to the pairs in boolean mask (keeps order)."""
    out = {}
    for k, v in D.items():
        if k == "A":
            out[k] = v[:, mask]
        elif k == "pairs":
            out[k] = [p for p, m in zip(v, mask) if m]
        else:
            out[k] = v[mask]
    return out


class Design:
    """Precomputes every label-free piece for dataset D (all key pairs,
    including the dropped ones, which only feed the stratifier key)."""

    def __init__(self, D):
        self.D = D
        self.ana = D["ana"]
        self.A = D["A"][:, self.ana]                        # (V,p,N) analysis pairs
        task = D["task"]
        agent_a = D["agent"][self.ana]
        task_a = task[self.ana]
        # LOAO "others" in index order, padded with -1 (mimics loao_stratifier_key)
        by = {}
        for i, t in enumerate(task):
            by.setdefault(t, []).append(i)
        mx = max(len(v) for v in by.values()) - 1
        oth = -np.ones((len(task), mx), int)
        for i, t in enumerate(task):
            o = [j for j in by[t] if j != i]
            if not o:
                raise ValueError("task with a single agent")
            oth[i, :len(o)] = o
        self.oth = oth
        self.noth = (oth >= 0).sum(1)
        self.n_real = replay(self.A)                        # (V,p) label-free
        self.Eq = ETAB[self.A.sum(-1)]                      # (V,p) label-free
        pos = {(a, t): i for i, (a, t) in enumerate(zip(agent_a, task_a))}
        self.t1b = []
        for d, s in (("a1", "a2"), ("a3", "a4")):
            ts = sorted({t for (a, t) in pos if a == d} & {t for (a, t) in pos if a == s})
            self.t1b.append((np.array([pos[(d, t)] for t in ts], int),
                             np.array([pos[(s, t)] for t in ts], int)))

    def key(self, Cfull):
        pm = Cfull.mean(1)
        s = np.zeros(len(pm))
        for c in range(self.oth.shape[1]):     # sequential sum, as np.mean does for n<8
            o = self.oth[:, c]
            s = s + np.where(o >= 0, pm[np.maximum(o, 0)], 0.0)
        return (s / self.noth)[self.ana]

    # ---------------------------------------------------------------
    def metrics(self, Cfull, key_fixed=None, perms=None):
        """C1-C4 quantities for gold matrix Cfull (all key pairs x N).

        key_fixed : stratifier key (analysis pairs) for the 'fixed strata' variant.
        perms     : (M,p,N) permutation indices for the order-test null (or None).
        """
        C = Cfull[self.ana]
        A = self.A
        V = A.shape[0]
        out = {}
        AC = A & C[None]
        nC = C.sum(); nW = C.size - nC
        eta = AC.sum((1, 2)) / nC
        alpha = (A & ~C[None]).sum((1, 2)) / nW
        out.update(eta=eta, alpha=alpha, margin=eta - alpha, correct_share=float(C.mean()))
        d = []
        for i_d, i_s in self.t1b:
            for v in JUDGES:
                al = [(A[v, ii] & ~C[ii]).sum() / (~C[ii]).sum() for ii in (i_d, i_s)]
                d.append(al[1] - al[0])
        out["dalpha"] = np.array(d)
        n_ref = replay(AC)
        Er = ETAB[AC.sum(-1)]
        out["forf"] = 1 - self.n_real.sum(1) / n_ref.sum(1)
        out["pred"] = 1 - self.Eq.sum(1) / Er.sum(1)
        sv = C.any(1)
        out["n_solved_pairs"] = int(sv.sum())
        out["forf_solved"] = 1 - self.n_real[:, sv].sum(1) / n_ref[:, sv].sum(1)
        out["pred_solved"] = 1 - self.Eq[:, sv].sum(1) / Er[:, sv].sum(1)
        keys = {"recomputed": self.key(Cfull)}
        if key_fixed is not None:
            keys["fixed"] = key_fixed
        for kname, key in keys.items():
            order = np.argsort(key, kind="stable")
            sts = [st for st in np.array_split(order, N_STRATA) if len(st)]
            S = len(sts)
            meas = np.zeros((V, S)); pred = np.zeros((V, S)); p = np.zeros(S)
            for si, st in enumerate(sts):
                p[si] = C[st].mean()
                meas[:, si] = 1 - self.n_real[:, st].sum(1) / n_ref[:, st].sum(1)
                pred[:, si] = 1 - self.Eq[:, st].sum(1) / Er[:, st].sum(1)
            r = {"p": p, "meas": meas, "pred": pred,
                 "slope_meas": np.array([slope(p, meas[v]) for v in range(V)]),
                 "slope_pred": np.array([slope(p, pred[v]) for v in range(V)]),
                 "hard": meas[:, 0], "easy": meas[:, -1],
                 "order_diff": float(np.mean(meas - pred))}
            if perms is not None:
                M = perms.shape[0]
                rr = np.arange(C.shape[0])[None, :, None]
                Cp = C[rr, perms]
                Ap = A[:, rr, perms]
                nr = replay(Ap); nf = replay(Ap & Cp[None])     # (V,M,p)
                nm = np.zeros((V, M, S))
                for si, st in enumerate(sts):
                    nm[:, :, si] = 1 - nr[:, :, st].sum(-1) / nf[:, :, st].sum(-1)
                null = (nm - pred[:, None, :]).mean(axis=(0, 2))
                lo, hi = np.quantile(null, [0.025, 0.975])
                r.update(null_lo=float(lo), null_hi=float(hi),
                         order_inside=bool(lo <= r["order_diff"] <= hi), null_draws=null)
            out["strata_" + kname] = r
        return out


def make_perms(rng, M, P):
    return np.argsort(rng.random((M, P, N)), axis=2)


def boot_datasets(D, rng, B):
    """Cluster bootstrap over repositories of dataset D. Each drawn copy of a
    repository gets its own task ids, so the LOAO key, strata and Table-1B
    matching are recomputed correctly inside the resample."""
    reps = np.unique(D["repo"])
    members = {r: np.where(D["repo"] == r)[0] for r in reps}
    for _ in range(B):
        pick = rng.choice(reps, size=len(reps), replace=True)
        idx = np.concatenate([members[r] for r in pick])
        tag = np.concatenate([np.full(len(members[r]), k) for k, r in enumerate(pick)])
        sub = {"C": D["C"][idx], "A": D["A"][:, idx], "agent": D["agent"][idx],
               "task": np.char.add(np.char.add(D["task"][idx], "#"), tag.astype(str)),
               "ana": D["ana"][idx], "repo": D["repo"][idx]}
        yield sub


def summarise_metrics(m, with_null=True):
    """JSON-friendly dict of one metrics() result."""
    def f(x):
        return [round(float(v), 4) for v in np.atleast_1d(x)]
    out = {"eta": dict(zip(VNAMES, f(m["eta"]))), "alpha": dict(zip(VNAMES, f(m["alpha"]))),
           "margin": dict(zip(VNAMES, f(m["margin"]))),
           "correct_share": round(m["correct_share"], 4),
           "table1B_delta_alpha": dict(zip(T1B_NAMES, f(m["dalpha"]))),
           "forfeiture_K10": dict(zip(VNAMES, f(m["forf"]))),
           "forfeiture_predicted_K10": dict(zip(VNAMES, f(m["pred"]))),
           "n_pairs_with_correct": m["n_solved_pairs"],
           "forfeiture_solved_pairs": dict(zip(VNAMES, f(m["forf_solved"]))),
           "predicted_solved_pairs": dict(zip(VNAMES, f(m["pred_solved"])))}
    for kn in ("recomputed", "fixed"):
        if "strata_" + kn not in m:
            continue
        r = m["strata_" + kn]
        o = {"stratum_solve_rate": f(r["p"]),
             "measured_by_stratum": {v: f(r["meas"][i]) for i, v in enumerate(VNAMES)},
             "predicted_by_stratum": {v: f(r["pred"][i]) for i, v in enumerate(VNAMES)},
             "slope_measured": dict(zip(VNAMES, f(r["slope_meas"]))),
             "slope_predicted": dict(zip(VNAMES, f(r["slope_pred"]))),
             "order_test_mean_diff": round(r["order_diff"], 4)}
        if with_null and "null_lo" in r:
            o["order_null_95"] = [round(r["null_lo"], 4), round(r["null_hi"], 4)]
            o["order_inside_null"] = r["order_inside"]
        out["strata_" + kn] = o
    return out
