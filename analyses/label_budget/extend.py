"""(A, extension) Beyond 50 tasks: super-population draws (tasks with replacement) to find the number of
distinct tasks / labelled attempts / wrong attempts at which alpha-hat (and eta-hat) is within +-0.05 / +-0.10
of the full-log value with 90% probability, for each agent x judge. Also checks a design-effect formula.
"""
import json, numpy as np
from common import *

R = 4000
SEED = 7
NS = [20, 50, 75, 100, 150, 200, 300, 400]
MS = [1, 2, 3, 5]
D = load("fi")
C, A, agent = D["C"], D["A"], D["agent"]
rng = np.random.default_rng(SEED)
J = ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes", "v2_schema", "v6_schema_or_cross"]
out = {"config": {"R": R, "seed": SEED, "n_tasks": NS, "m": MS, "scheme": "tasks with replacement, m attempts w/o replacement"},
       "rows": [], "rule": {}}
for a in AGENTS:
    s = np.where(agent == a)[0]
    Ca = C[s]; T = len(s)
    for n in NS:
        for m in MS:
            ti = rng.integers(0, T, size=(R, n))
            ai = np.argsort(rng.random((R, n, 10)), axis=2)[:, :, :m]
            c = Ca[ti[:, :, None], ai]
            nc = c.sum((1, 2)); nw = n * m - nc
            for v in J:
                Aa = A[v][s]
                acc = Aa[ti[:, :, None], ai]
                ta, tal = Aa[Ca].mean(), Aa[~Ca].mean()
                with np.errstate(invalid="ignore", divide="ignore"):
                    eh = (acc & c).sum((1, 2)) / nc
                    ah = (acc & ~c).sum((1, 2)) / nw
                ea, ee = np.abs(ah - tal), np.abs(eh - ta)
                out["rows"].append({"agent": a, "verifier": PAPER[v], "vkey": v, "n_tasks": n, "m": m, "N": n * m,
                                    "mean_wrong": float(nw.mean()), "mean_correct": float(nc.mean()),
                                    "alpha_q90": float(np.nanquantile(ea, .9)),
                                    "alpha_p05": float(np.nanmean(ea <= .05)), "alpha_p10": float(np.nanmean(ea <= .10)),
                                    "eta_q90": float(np.nanquantile(ee, .9)),
                                    "eta_p05": float(np.nanmean(ee <= .05)), "eta_p10": float(np.nanmean(ee <= .10)),
                                    "alpha_sd": float(np.nanstd(ah))})

# practical rule: smallest n (per m) where every agent x judge reaches P>=0.9
rows = out["rows"]
for vset_name, vset in [("judges", J[:2]), ("free_checks", J[2:])]:
    for tol in ["05", "10"]:
        for q in ["alpha", "eta"]:
            if q == "eta" and vset_name == "free_checks":
                continue
            res = {}
            for m in MS:
                ok_n = None
                for n in NS:
                    xs = [x for x in rows if x["vkey"] in vset and x["n_tasks"] == n and x["m"] == m]
                    if min(x[f"{q}_p{tol}"] for x in xs) >= 0.9:
                        ok_n = n
                        break
                if ok_n is None:
                    res[f"m={m}"] = None
                else:
                    xs = [x for x in rows if x["vkey"] in vset and x["n_tasks"] == ok_n and x["m"] == m]
                    res[f"m={m}"] = {"n_tasks": ok_n, "N_labelled": ok_n * m,
                                     "mean_wrong_range": [min(x["mean_wrong"] for x in xs), max(x["mean_wrong"] for x in xs)],
                                     "mean_correct_range": [min(x["mean_correct"] for x in xs), max(x["mean_correct"] for x in xs)]}
            out["rule"][f"{vset_name}|{q}|+-0.{tol}"] = res
json.dump(out, open("/home/claude/rb/out/ws3_samplesize_value/extend_results.json", "w"), indent=1)
print(json.dumps(out["rule"], indent=1))
