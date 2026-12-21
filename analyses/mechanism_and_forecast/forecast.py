"""Forecast forfeiture for UNSEEN tasks or an UNSEEN agent from label-free logs.
Per pair we observe m = number of judge accepts out of N = 10 (no labels). With rates (eta, alpha)
from labelled data elsewhere, q = p*eta + (1-p)*alpha gives r = p*eta = eta*(q - alpha)/(eta - alpha).
Predicted forfeiture = 1 - sum E_hat(m) / sum E_hat(N*r_hat) (paper's finite-sample E table, linear
interpolation at non-integer counts). Measured = paper's replay definition (assaylib.Design.metrics)."""
import sys, json
import numpy as np
sys.path.insert(0, "<repo_root>/analyses/common")
import assaylib as L

D = L.load(); G = L.Design(D)
ana = D["ana"]; C = D["C"][ana]; A = D["A"][:, ana]
agent = D["agent"][ana]; repo = D["repo"][ana]; task = D["task"][ana]
N = L.N; ET = L.ETAB
def Ehat(s):
    s = np.clip(s, 0, N); lo = np.floor(s).astype(int); hi = np.minimum(lo + 1, N)
    return ET[lo] + (s - lo) * (ET[hi] - ET[lo])
def rates(mask, v):
    a = A[v][mask]; c = C[mask]
    return (a & c).sum() / c.sum(), (a & ~c).sum() / (~c).sum()
def r_hat(m, eta, alpha):
    q = m / N
    return np.clip(eta * (q - alpha) / max(eta - alpha, 1e-9), 0, q)
key = G.key(D["C"]); order = np.argsort(key, kind="stable"); sts = np.array_split(order, 5)
m_all = A.sum(-1)                       # (V,P) accept counts, label-free
n_real = L.replay(A); n_ref = L.replay(A & C[None])
rng = np.random.default_rng(20261121)
out = {}
for v, jn in ((2, "same-family judge"), (3, "cross-family judge"), (0, "execution check")):
    res = {}
    for ag in ["a1", "a2", "a3", "a4", "all"]:
        sel = np.ones(len(C), bool) if ag == "all" else (agent == ag)
        meas = 1 - n_real[v, sel].sum() / n_ref[v, sel].sum()
        own = 1 - ET[m_all[v, sel]].sum() / ET[(A[v] & C)[sel].sum(-1)].sum()
        # (1) unseen tasks: rates from the same agent's other repositories (leave one repository out)
        rh = np.zeros(len(C))
        for i in np.where(sel)[0]:
            pass
        for R in np.unique(repo[sel]):
            tgt = sel & (repo == R)
            src = ((agent == agent[tgt][0]) if ag != "all" else np.ones(len(C), bool)) & (repo != R)
            if ag == "all":
                # per agent separately, then pooled
                for a_ in np.unique(agent[tgt]):
                    t2 = tgt & (agent == a_); s2 = (agent == a_) & (repo != R)
                    e, al = rates(s2, v); rh[t2] = r_hat(m_all[v, t2], e, al)
            else:
                e, al = rates(src, v); rh[tgt] = r_hat(m_all[v, tgt], e, al)
        p_tasks = 1 - ET[m_all[v, sel]].sum() / Ehat(N * rh[sel]).sum()
        # (2) unseen agent: rates from the other three agents (all tasks)
        if ag != "all":
            e, al = rates(agent != ag, v)
            p_agent = 1 - ET[m_all[v, sel]].sum() / Ehat(N * r_hat(m_all[v, sel], e, al)).sum()
        else:
            rr = np.zeros(len(C))
            for a_ in ["a1", "a2", "a3", "a4"]:
                e, al = rates(agent != a_, v); t2 = agent == a_; rr[t2] = r_hat(m_all[v, t2], e, al)
            p_agent = 1 - ET[m_all[v, sel]].sum() / Ehat(N * rr[sel]).sum()
        # (3) small labelled sample of the same agent: 100 tasks x 2 attempts, 1,000 draws
        idx = np.where(sel)[0]
        errs = []
        if ag != "all":
            for _ in range(1000):
                tk = rng.choice(idx, size=min(100, len(idx)), replace=False)
                at = np.array([rng.choice(N, 2, replace=False) for _ in tk])
                a = A[v][tk[:, None], at]; c = C[tk[:, None], at]
                e = (a & c).sum() / max(c.sum(), 1); al = (a & ~c).sum() / max((~c).sum(), 1)
                pr = 1 - ET[m_all[v, sel]].sum() / Ehat(N * r_hat(m_all[v, sel], e, al)).sum()
                errs.append(pr - meas)
            errs = np.array(errs)
        row = {"measured": round(meas, 3), "own_labels_eq1": round(own, 3),
               "unseen_tasks_LORO": round(p_tasks, 3), "unseen_agent": round(p_agent, 3)}
        if ag != "all":
            row["labelled_100x2_err_mean"] = round(float(errs.mean()), 3)
            row["labelled_100x2_err_90"] = [round(float(x), 3) for x in np.quantile(errs, [0.05, 0.95])]
            row["labelled_100x2_share_within_0.05"] = round(float((np.abs(errs) <= 0.05).mean()), 3)
        res[ag] = row
    # strata, pooled, unseen-task forecast
    rh = np.zeros(len(C))
    for R in np.unique(repo):
        for a_ in np.unique(agent):
            t2 = (repo == R) & (agent == a_); s2 = (agent == a_) & (repo != R)
            if t2.any():
                e, al = rates(s2, v); rh[t2] = r_hat(m_all[v, t2], e, al)
    res["strata_hard_to_easy"] = [
        {"measured": round(1 - n_real[v, st].sum() / n_ref[v, st].sum(), 3),
         "unseen_tasks": round(1 - ET[m_all[v, st]].sum() / Ehat(N * rh[st]).sum(), 3)} for st in sts]
    out[jn] = res
json.dump(out, open("forecast_results.json", "w"), indent=1)
for jn, res in out.items():
    print("==", jn)
    for k, r in res.items():
        print(k, r)
