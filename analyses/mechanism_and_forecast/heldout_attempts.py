"""Out-of-sample forecast within pairs, main log and E12: per-pair counts from attempts 1-5 predict
forfeiture measured by replay on attempts 6-10 (K = 5). Paper's finite-sample E table for N = 5, K = 5.
Repository-cluster bootstrap (2,000 draws) for the gap measured - predicted."""
import sys, json
import numpy as np
sys.path.insert(0, "<repo_root>/analyses/common")
import assaylib as L
import assay_metrics as am
E5 = am._unbiased_E_table(5, 5)
def rep(a):  # stop at first accept, cap 5
    hit = a.any(-1); return np.where(hit, a.argmax(-1) + 1, 5).astype(float)
out = {}
for name, path in (("main", f"{L.ROOT}/results_e11FI/attempts.jsonl"),
                   ("E12", f"{L.ROOT}/e12_bigred/results_e11FI/attempts.jsonl")):
    D = L.load(path)
    if name == "main":
        ana = D["ana"]
    else:
        import json as J
        rows = [J.loads(l) for l in open(path)]
        bad = {(r["agent"], r["task"]) for r in rows if any(r["verifiers"][k] is None for k in L.VKEYS)}
        ana = np.array([p not in bad for p in D["pairs"]])
    C = D["C"][ana]; A = D["A"][:, ana]
    t2r = json.load(open(f"{L.ROOT}/data/task_to_publication.json"))
    repo = np.array([t2r[t] for t in D["task"][ana]])
    Ce, Ae = C[:, :5], A[:, :, :5]; Cl, Al = C[:, 5:], A[:, :, 5:]
    num = E5[Ae.sum(-1)]; den = E5[(Ae & Ce[None]).sum(-1)]
    nr = rep(Al); nf = rep(Al & Cl[None])
    reps = np.unique(repo); mem = {r: np.where(repo == r)[0] for r in reps}
    rng = np.random.default_rng(7)
    res = {"pairs": int(len(C))}
    for v, vn in enumerate(L.VNAMES):
        pred = 1 - num[v].sum() / den[v].sum(); meas = 1 - nr[v].sum() / nf[v].sum()
        g = []
        for _ in range(2000):
            idx = np.concatenate([mem[r] for r in rng.choice(reps, len(reps))])
            g.append((1 - nr[v, idx].sum() / nf[v, idx].sum()) - (1 - num[v, idx].sum() / den[v, idx].sum()))
        res[vn] = {"measured_6to10": round(meas, 3), "predicted_from_1to5": round(pred, 3),
                   "gap": round(meas - pred, 3), "gap_ci": [round(x, 3) for x in np.quantile(g, [.025, .975])]}
    out[name] = res
json.dump(out, open("heldout_attempts_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
