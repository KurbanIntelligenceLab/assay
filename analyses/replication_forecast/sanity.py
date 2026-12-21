"""Step 0: reproduce the CONTEXT.md sanity numbers on the main FI log, and check
the vectorised Table 1B against a literal copy of the production code."""
import json
from collections import defaultdict

import numpy as np

from common import *

sys.path.insert(0, f"{AAMAS}/code")
import assay_pipeline as ap  # noqa: E402

D = load()
An = Analysis(D)
C0 = D["C"]
C = C0[D["ana"]]
ag = An.agent
res = {}
print("pairs total", len(D["pairs"]), "analysis", int(D["ana"].sum()),
      "dropped", [p for p, a in zip(D["pairs"], D["ana"]) if not a])
res["correct_share"] = {"all": C.mean(), **{a: C[ag == a].mean() for a in ["a1", "a2", "a3", "a4"]}}
m = An.point(C0)
res["table1"] = {VN[v]: {"eta": m["eta"][v], "alpha": m["alpha"][v]} for v in range(5)}
picks = An.draws(4000, 20261121)
bt = An.boot(C0, picks)
res["forfeiture_K10"] = {VN[v]: {"est": m["forf"][v], "ci": q(bt["forf"][:, v]), "pred": m["pred"][v]}
                         for v in range(5)}
sv = C.any(1)
nref = m["nref"]
res["n_pairs_no_correct"] = int((~sv).sum())
res["forfeiture_pairs_with_correct"] = {
    VN[v]: {"meas": 1 - An.n_real[v, sv].sum() / nref[v, sv].sum(),
            "pred": 1 - An.Eq[v, sv].sum() / m["Er"][v, sv].sum()} for v in range(5)}
res["strata"] = {"p": m["p"], "hard": dict(zip(VN, m["hard"])), "easy": dict(zip(VN, m["easy"])),
                 "slope": dict(zip(VN, m["slope"])), "slope_pred": dict(zip(VN, m["slope_pred"]))}
for wi, v in enumerate(bt["which"]):
    res["strata"][f"ci|{VN[v]}"] = {"hard": q(bt["hard"][:, wi]), "easy": q(bt["easy"][:, wi]),
                                    "hard_minus_easy": q(bt["diff"][:, wi]), "slope": q(bt["slope"][:, wi])}
ot = order_test(C0, An, D, n_perm=1000, seed=11)
res["order_test"] = ot
print(json.dumps(r4(res), indent=1))

# ---- Table 1B: vectorised vs literal production code
t1 = table1b(D, C0)
R = {f"{r['agent']}|{r['task']}|{r['attempt']}": r for r in D["rows"]}
keys = sorted(R)
pub = PUB
items = lambda ks: [(k.split("|")[0], k.split("|")[1]) for k in ks]


def scaffold_literal(acc, direct, debug, side):     # copied from assay_pipeline.stage_e11
    ks = [k for k in keys if R[k]["agent"] in (direct, debug) and acc.get(k) is not None
          and R[k]["correct"] == side]

    def Dfn(i):
        sub = [ks[j] for j in i]
        num = den = 0.0
        for t in {R[k]["task"] for k in sub}:
            a = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == debug]
            b = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == direct]
            if a and b:
                w = min(len(a), len(b)); num += w * (np.mean(a) - np.mean(b)); den += w
        return num / den if den else float("nan")
    est = Dfn(np.arange(len(ks)))
    _, lo, hi, p = ap.cluster_bootstrap_p(items(ks), pub, Dfn, 2000, 7)
    return est, lo, hi


lit = {}
for name, (d_, s_), vk in T1B:
    acc = {k: R[k]["verifiers"][vk] for k in keys}
    lit[name] = {}
    for side, lab in ((False, "delta_alpha"), (True, "delta_eta")):
        est, lo, hi = scaffold_literal(acc, d_, s_, side)
        vv = t1[name][lab]
        lit[name][lab] = [est, lo, hi]
        print(f"{name:52s} {lab:11s} literal {est:+.4f} [{lo:.4f},{hi:.4f}]  "
              f"vectorised {vv['est']:+.4f} [{vv['ci'][0]:.4f},{vv['ci'][1]:.4f}]")
        assert abs(est - vv["est"]) < 1e-12 and abs(lo - vv["ci"][0]) < 1e-9 and abs(hi - vv["ci"][1]) < 1e-9
print("Table 1B vectorised == literal production: OK")
res["table1B_production"] = t1
res["table1B_paper"] = T1B_PAPER
res["settings"] = {"forfeiture_bootstrap": {"B": 4000, "seed": 20261121, "unit": "repository (30)"},
                   "table1B_bootstrap": {"B": 2000, "seed": 7, "unit": "publication, production stream"},
                   "order_null": {"n_perm": 1000, "seed": 11}}
json.dump(r4({k: v for k, v in res.items()}), open(f"{OUT}/sanity.json", "w"), indent=1)
