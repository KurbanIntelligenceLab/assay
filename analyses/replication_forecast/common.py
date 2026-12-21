"""Shared loaders and metric code for the free_labels_e12 analyses.

Conventions (CONTEXT.md, rebuttal_2026-11/analyses):
- Pairs ordered agent-major (a1..a4), then numeric task id.
- LOAO stratifier key computed on all 408 pairs, then restricted to the 404
  analysis pairs (drop a1/61, a2/66, a2/75, a4/32: one null judge verdict each).
- Strata: stable argsort of the key, np.array_split into 5; stratum 0 = hardest.
- Forfeiture (Eq. 3) = 1 - sum n / sum n_ref, stop-at-first-accept replay in
  logged order, cap K = 10; reference = accept AND correct.
- Predicted = same ratio with each pair's expected attempts from
  assay_metrics.expected_attempts_unbiased on its 10-attempt counts.
- Repository-cluster bootstrap over the 30 repositories of
  data/task_to_publication.json. Stratum quantities in a resample: key values
  held at their full-sample values, strata re-cut on the resample's own key
  order (exactly as the production e4b_profile(idx=...) does).
- Table 1B scaffold contrasts: production definition
  (assay_pipeline.stage_e11 'scaffold_within_judge_model'), re-implemented in
  vectorised form with the production bootstrap (publication clusters, 2,000
  draws = 10000//5, seed 7), reproducing its RNG stream draw for draw.
"""
from __future__ import annotations

import json
import sys

import numpy as np

AAMAS = "<repo_root>"
sys.path.insert(0, f"{AAMAS}/code")
import assay_metrics as am  # noqa: E402  (authors' production helpers)

MAIN_LOG = f"{AAMAS}/results_e11FI/attempts.jsonl"
E12_LOG = f"{AAMAS}/e12_bigred/results_e11FI/attempts.jsonl"
PUB_MAP = f"{AAMAS}/data/task_to_publication.json"
OUT = f"{AAMAS}/rebuttal_2026-11/new_experiments/free_labels_e12"

K = 10
N = 10
S = 5
VKEYS = ["v1_executes", "v2_schema", "v4_judge_same_family",
         "v5_judge_cross_family", "v6_schema_or_cross"]
PAPER = {"v1_executes": "v1 execution", "v2_schema": "v2 schema",
         "v4_judge_same_family": "v3 same-family judge",
         "v5_judge_cross_family": "v4 cross-family judge",
         "v6_schema_or_cross": "v5 composite"}
VN = [PAPER[v] for v in VKEYS]
IV1, IV3, IV4 = 0, 2, 3          # indices of v1 exec, v3 same-family, v4 cross-family
DROP = {("a1", "61"), ("a2", "66"), ("a2", "75"), ("a4", "32")}
REF_FAIL = {"11", "12", "15", "17", "30", "31", "44", "52", "70", "72", "74", "75", "97"}
ETAB = am._unbiased_E_table(N, K)
PUB = json.load(open(PUB_MAP))


def load(path=MAIN_LOG):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    keys = sorted({(r["agent"], r["task"]) for r in rows}, key=lambda k: (k[0], int(k[1])))
    pos = {k: i for i, k in enumerate(keys)}
    P = len(keys)
    C = np.zeros((P, N), bool)
    A = np.zeros((len(VKEYS), P, N), bool)
    null = np.zeros((len(VKEYS), P, N), bool)
    fig = np.zeros(P, bool)
    scores = np.empty((P, N), object)
    seen = np.zeros((P, N), int)
    for r in rows:
        i, j = pos[(r["agent"], r["task"])], r["attempt"] - 1
        seen[i, j] += 1
        C[i, j] = bool(r["correct"])
        for v, vk in enumerate(VKEYS):
            b = r["verifiers"][vk]
            null[v, i, j] = b is None
            A[v, i, j] = bool(b)
        fig[i] = r["figure_task"]
        scores[i, j] = r["primary_grader_scores"]
    assert (seen == 1).all(), "log is not exactly one row per (pair, attempt)"
    agent = np.array([k[0] for k in keys])
    task = np.array([k[1] for k in keys])
    anypair_null = null.any((0, 2))
    return dict(C=C, A=A, null=null, fig=fig, scores=scores, agent=agent, task=task,
                repo=np.array([PUB[t] for t in task]), pairs=keys,
                ana=~anypair_null, rows=rows)


def gold_at_passmark(D, pm, tol=1e-9):
    """Figure attempts correct iff every stored GPT-4o score >= pm (task 63 stores
    two scores, one per figure, AND rule); attempts with no score (no output)
    stay wrong; non-figure attempts unchanged."""
    C = D["C"].copy()
    P = C.shape[0]
    for i in range(P):
        if not D["fig"][i]:
            continue
        for j in range(N):
            s = D["scores"][i, j]
            C[i, j] = (s is not None) and len(s) > 0 and all(x >= pm - tol for x in s)
    return C


# ------------------------------------------------------------------ basics
def replay(acc):
    """(..., P, N) -> attempts consumed by stop-at-first-accept, cap K."""
    a = acc[..., :K]
    hit = a.any(-1)
    return np.where(hit, a.argmax(-1) + 1, K).astype(float)


def loao_key(Cfull, task):
    return am.loao_stratifier_key(Cfull, list(task))


def strata_of(key):
    order = np.argsort(np.asarray(key, float), kind="stable")
    return [st for st in np.array_split(order, S) if len(st)]


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def q(x, lo=0.025, hi=0.975):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, lo)), float(np.quantile(x, hi))]


def r4(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r4(v) for v in x]
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ------------------------------------------------------------------ core metrics
class Analysis:
    """Label-free pieces for the analysis pairs of a dataset D."""

    def __init__(self, D):
        self.D = D
        self.ana = D["ana"]
        self.A = D["A"][:, self.ana]
        self.repo = D["repo"][self.ana]
        self.task = D["task"][self.ana]
        self.agent = D["agent"][self.ana]
        self.n_real = replay(self.A)                 # (V,p)
        self.Eq = ETAB[self.A.sum(-1)]               # (V,p)
        reps = sorted(set(D["repo"]))
        self.reps = reps
        self.members = {r: np.flatnonzero(self.repo == r) for r in reps}

    def point(self, Cfull):
        """Every per-label quantity on the analysis pairs."""
        C = Cfull[self.ana]
        A = self.A
        out = {}
        nC, nW = C.sum(), (~C).sum()
        out["eta"] = (A & C[None]).sum((1, 2)) / nC
        out["alpha"] = (A & ~C[None]).sum((1, 2)) / nW
        out["correct_share"] = float(C.mean())
        AC = A & C[None]
        nref = replay(AC)
        Er = ETAB[AC.sum(-1)]
        out["forf"] = 1 - self.n_real.sum(1) / nref.sum(1)
        out["pred"] = 1 - self.Eq.sum(1) / Er.sum(1)
        key = loao_key(Cfull, self.D["task"])[self.ana]
        sts = strata_of(key)
        p = np.array([C[st].mean() for st in sts])
        meas = np.array([[1 - self.n_real[v, st].sum() / nref[v, st].sum() for st in sts]
                         for v in range(A.shape[0])])
        pred = np.array([[1 - self.Eq[v, st].sum() / Er[v, st].sum() for st in sts]
                         for v in range(A.shape[0])])
        out.update(key=key, strata=sts, p=p, meas=meas, predS=pred,
                   hard=meas[:, 0], easy=meas[:, -1],
                   slope=np.array([ols_slope(p, meas[v]) for v in range(A.shape[0])]),
                   slope_pred=np.array([ols_slope(p, pred[v]) for v in range(A.shape[0])]),
                   order_diff=float(np.mean(meas - pred)), nref=nref, Er=Er)
        return out

    # ------------------------------------------------------- bootstrap
    def draws(self, B, seed):
        rng = np.random.default_rng(seed)
        R = len(self.reps)
        return [rng.integers(0, R, R) for _ in range(B)]

    def boot(self, Cfull, picks, key=None, which=(IV1, IV3, IV4)):
        """Repository bootstrap of whole-log forfeiture (all 5 verifiers) and,
        for `which`, hardest / easiest stratum forfeiture, hard-easy and slope.
        Key held at its full-sample values; strata re-cut per resample."""
        C = Cfull[self.ana]
        if key is None:
            key = loao_key(Cfull, self.D["task"])[self.ana]
        AC = self.A & C[None]
        nref = replay(AC)
        nr = self.n_real
        Bn = len(picks)
        forf = np.zeros((Bn, nr.shape[0]))
        hard = np.zeros((Bn, len(which))); easy = np.zeros_like(hard); slp = np.zeros_like(hard)
        alpha = np.zeros((Bn, nr.shape[0])); eta = np.zeros_like(alpha)
        accW = (self.A & ~C[None]).sum(-1); accC = AC.sum(-1)       # (V,p)
        nW = (~C).sum(-1); nC = C.sum(-1)                           # (p,)
        pm = C.mean(1)
        for b, pick in enumerate(picks):
            idx = np.concatenate([self.members[self.reps[k]] for k in pick])
            forf[b] = 1 - nr[:, idx].sum(1) / nref[:, idx].sum(1)
            alpha[b] = accW[:, idx].sum(1) / nW[idx].sum()
            eta[b] = accC[:, idx].sum(1) / nC[idx].sum()
            order = np.argsort(key[idx], kind="stable")
            sts = [idx[st] for st in np.array_split(order, S)]
            p = np.array([pm[st].mean() for st in sts])
            for wi, v in enumerate(which):
                m = np.array([1 - nr[v, st].sum() / nref[v, st].sum() if nref[v, st].sum() > 0
                              else np.nan for st in sts])
                hard[b, wi], easy[b, wi] = m[0], m[-1]
                slp[b, wi] = ols_slope(p, m)
        return dict(forf=forf, hard=hard, easy=easy, diff=hard - easy, slope=slp,
                    alpha=alpha, eta=eta, which=list(which))


def order_test(Cfull, An, D, n_perm=1000, seed=11):
    """Production order test: 25 cells, perpair, split 'same', within-pair
    permutation null (assay_metrics.e4_cells / e4_null_permutation)."""
    C = Cfull[D["ana"]]
    key = loao_key(Cfull, D["task"])[D["ana"]]
    chk = {vk: An.A[v] for v, vk in enumerate(VKEYS)}
    e = am.e4_endpoints(am.e4_cells(C, chk, S, K, key, "perpair", "same"))
    nul = am.e4_null_permutation(C, chk, S, K, key, n_sim=n_perm, seed=seed,
                                 estimator="perpair", split="same")
    lo, hi = nul["paired_diff_null_ci"]
    return {"mean_diff": e["paired_diff"], "ols_slope": e["ols_slope"],
            "null_95": [lo, hi], "inside": bool(lo <= e["paired_diff"] <= hi),
            "n_perm": n_perm, "seed": seed}


# ------------------------------------------------------------------ Table 1B
T1B = [  # (paper row label, backbone (direct, debug), verifier key carrying that judge model)
    ("DeepSeek judge / DeepSeek solver (v3 same-family)", ("a1", "a2"), "v4_judge_same_family"),
    ("DeepSeek judge / Claude solver (v4 cross-family)", ("a3", "a4"), "v5_judge_cross_family"),
    ("Claude judge / Claude solver (v3 same-family)", ("a3", "a4"), "v4_judge_same_family"),
    ("Claude judge / DeepSeek solver (v4 cross-family)", ("a1", "a2"), "v5_judge_cross_family"),
]
T1B_PAPER = {"alpha": [0.17, 0.08, 0.07, 0.09], "alpha_ci": [[0.11, 0.24], [0.04, 0.12], [0.03, 0.11], [0.04, 0.14]],
             "eta": [-0.01, -0.03, 0.03, 0.02]}


def scaffold_contrast(D, Cfull, direct, debug, vkey, side, n_boot=2000, seed=7):
    """Production 'scaffold_within_judge_model' (assay_pipeline.stage_e11):
    among attempts with gold == side and a defined verdict, per task
    (rate_debug - rate_direct) weighted by min(n_debug, n_direct); publication
    cluster bootstrap reproducing cluster_bootstrap_p's RNG stream."""
    v = VKEYS.index(vkey)
    A, null, agent, task = D["A"][v], D["null"][v], D["agent"], D["task"]
    tasks = sorted(set(task), key=int)
    na = {}; ka = {}; nb_ = {}; kb = {}
    pubs_present = set()
    for t in tasks:
        for ag, nn, kk in ((debug, na, ka), (direct, nb_, kb)):
            i = np.flatnonzero((agent == ag) & (task == t))
            if len(i) == 0:
                nn[t] = 0; kk[t] = 0; continue
            i = i[0]
            sel = (Cfull[i] == side) & ~null[i]
            nn[t] = int(sel.sum()); kk[t] = int((A[i] & sel).sum())
        if na[t] + nb_[t] > 0:
            pubs_present.add(PUB[t])
    w = np.array([min(na[t], nb_[t]) if (na[t] and nb_[t]) else 0 for t in tasks], float)
    d = np.array([(ka[t] / na[t] - kb[t] / nb_[t]) if (na[t] and nb_[t]) else 0.0 for t in tasks])
    est = float((w * d).sum() / w.sum()) if w.sum() else float("nan")
    pk = sorted(pubs_present)
    pidx = {p: k for k, p in enumerate(pk)}
    tp = np.array([pidx.get(PUB[t], -1) for t in tasks])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(pk), len(pk))
        mult = np.bincount(pick, minlength=len(pk)).astype(float)
        m = np.where(tp >= 0, mult[np.maximum(tp, 0)], 0.0)
        den = (m * w).sum()
        vals.append((m * w * d).sum() / den if den else np.nan)
    a = np.array(vals)
    return {"est": est, "ci": [float(np.nanquantile(a, .025)), float(np.nanquantile(a, .975))],
            "n_attempts": int(sum(na.values()) + sum(nb_.values()))}


def table1b(D, Cfull, n_boot=2000, seed=7):
    out = {}
    for name, (d_, s_), vk in T1B:
        out[name] = {"delta_alpha": scaffold_contrast(D, Cfull, d_, s_, vk, False, n_boot, seed),
                     "delta_eta": scaffold_contrast(D, Cfull, d_, s_, vk, True, n_boot, seed)}
    return out
