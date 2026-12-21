"""Step 1: reproduce CONTEXT.md sanity numbers."""
import json, numpy as np
from common import *

D = load("fi")
C, A, agent, task, repo = D["C"], D["A"], D["agent"], D["task"], D["repo"]
out = {"n_pairs": len(C)}
t1 = {}
for v in VKEYS:
    e = am.estimate_verifier_rates(C.ravel(), A[v].ravel())
    t1[PAPER[v]] = [round(e["eta"], 3), round(e["alpha"], 3)]
out["table1_eta_alpha"] = t1
B, SEED = 2000, 1
ff = {}
for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
    pt = forfeit(C, A[v])
    bs = [forfeit(C[i], A[v][i]) for i in repo_boot_idx(repo, B, SEED)]
    ff[PAPER[v]] = [round(pt, 3)] + [round(x, 3) for x in ci(bs)]
out["forfeiture_K10"] = ff
has = C.any(1)
out["pairs_no_correct"] = int((~has).sum())
sub = {}
for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
    sub[PAPER[v]] = {"measured": round(forfeit(C[has], A[v][has]), 3),
                     "predicted": round(forfeit_pred(C[has], A[v][has]), 3)}
out["forfeiture_pairs_with_correct"] = sub
# order test
key = am.loao_stratifier_key(C, task)
chk = {v: A[v] for v in VKEYS}
cells = am.e4_cells(C, chk, 5, 10, key, "perpair", "same")
ep = am.e4_endpoints(cells)
null = am.e4_null_permutation(C, chk, 5, 10, key, n_sim=300, seed=0, estimator="perpair", split="same")
out["order_test"] = {"n_cells": ep["n_cells"], "paired_diff": round(ep["paired_diff"], 4),
                     "null_ci": [round(x, 4) for x in null["paired_diff_null_ci"]]}
# same-family strata
order = np.argsort(key, kind="stable")
strata = np.array_split(order, 5)
v = "v4_judge_same_family"
fm = [forfeit(C[s], A[v][s]) for s in strata]
fp = [forfeit_pred(C[s], A[v][s]) for s in strata]
sr = [C[s].mean() for s in strata]
out["samefamily_strata_forfeit"] = [round(x, 3) for x in fm]
out["samefamily_slope_meas"] = round(float(np.polyfit(sr, fm, 1)[0]), 3)
out["samefamily_slope_pred"] = round(float(np.polyfit(sr, fp, 1)[0]), 3)
out["correct_share"] = {"all": round(C.mean(), 3), **{a: round(C[agent == a].mean(), 3) for a in AGENTS}}
# share of same-family reference attempts on no-correct pairs
nref = am._replay_many(A[v] & C, 10)
out["samefamily_ref_attempt_share_on_nocorrect"] = round(nref[~has].sum() / nref.sum(), 3)
print(json.dumps(out, indent=1))
json.dump(out, open("/home/claude/rb/out/ws3_samplesize_value/sanity.json", "w"), indent=1)
