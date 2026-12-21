"""How well do m labelled attempts per task estimate forfeiture (K=10)? Offline, main FI log."""
import json, sys, numpy as np
sys.path.insert(0, "<repo_root>/code")
import assay_metrics as am
LOG = "<repo_root>/results_e11FI/attempts.jsonl"
DROP = {("a1","61"),("a2","66"),("a2","75"),("a4","32")}
V = {"v3 same-family": "v4_judge_same_family", "v4 cross-family": "v5_judge_cross_family"}
rows = [json.loads(l) for l in open(LOG)]
by = {}
for r in rows: by.setdefault((r["agent"], r["task"]), []).append(r)
keys = [k for k in by if k not in DROP]
P = len(keys); C = np.zeros((P,10),bool); A = {v: np.zeros((P,10),bool) for v in V.values()}
for i,k in enumerate(keys):
    rs = sorted(by[k], key=lambda r: r["attempt"])
    for j,r in enumerate(rs):
        C[i,j] = r["correct"]
        for v in V.values(): A[v][i,j] = r["verifiers"][v]
agent = np.array([k[0] for k in keys])
def W_meas(Cm, Am, K): return 1 - am._replay_many(Am, K).sum() / am._replay_many(Am & Cm, K).sum()
def W_plug(Cm, Am, K):
    m = Cm.shape[1]
    q = Am.sum(1)/m; r = (Am & Cm).sum(1)/m
    return 1 - am.expected_attempts(q, K).sum() / am.expected_attempts(r, K).sum()
def W_unb(Cm, Am, K):
    m = Cm.shape[1]
    return 1 - am.expected_attempts_unbiased(Am.sum(1), m, K).sum() / am.expected_attempts_unbiased((Am & Cm).sum(1), m, K).sum()
rng = np.random.default_rng(20261123); R = 1000
out = {"n_pairs": P}
for vn, v in V.items():
    out[vn] = {"W_full_K10": round(float(W_meas(C, A[v], 10)), 3)}
    for scope in ["pooled", "per_agent"]:
        groups = [np.arange(P)] if scope == "pooled" else [np.where(agent == a)[0] for a in ["a1","a2","a3","a4"]]
        for m in [2,3,4,5]:
            errs_plug, errs_unbK, truthK = [], [], []
            for g in groups:
                truth10 = W_meas(C[g], A[v][g], 10)
                ep = []
                for _ in range(R):
                    idx = np.array([rng.choice(10, m, replace=False) for _ in g])
                    Cm = np.take_along_axis(C[g], idx, 1); Am = np.take_along_axis(A[v][g], idx, 1)
                    ep.append(W_plug(Cm, Am, 10) - truth10)
                errs_plug.append(np.array(ep))
            e = np.concatenate(errs_plug)
            worst_p10 = min(float(np.mean(np.abs(x) <= .10)) for x in errs_plug)
            worst_p05 = min(float(np.mean(np.abs(x) <= .05)) for x in errs_plug)
            out[vn][f"{scope}_m{m}"] = {"labels_per_agent": int(m * (P if scope=="pooled" else P/4)) if scope=="per_agent" else int(m*P),
                "mean_err": round(float(e.mean()),3), "median_abs": round(float(np.median(np.abs(e))),3),
                "P_within_.05_worst_group": round(worst_p05,3), "P_within_.10_worst_group": round(worst_p10,3)}
print(json.dumps(out, indent=1))
json.dump(out, open("sub_m_results.json","w"), indent=1)
