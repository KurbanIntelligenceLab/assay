"""Analysis A: shift the gold pass mark on the 64 figure tasks (GPT-4o mean score
>= 60 in the benchmark) to 50, 55, 65, 70; non-figure tasks unchanged.

Task 63 stores two scores (one per required figure) and its stored label is the
AND of both >= 60, so it is relabelled with the AND rule at each pass mark.

Everything is recomputed from the relabelled gold: rates, reference arm,
LOAO key and strata, order test, Table 1B. Verifier verdicts are unchanged.
The same bootstrap draws are used at every pass mark (common random numbers),
so paired differences against pass mark 60 get their own CI.
"""
import json
import time

import numpy as np

from common import *

PMS = [50, 55, 60, 65, 70]
B = 4000
SEED = 20261121
N_PERM = 1000
PERM_SEED = 11

t0 = time.time()
D = load()
An = Analysis(D)
C60 = gold_at_passmark(D, 60)
assert np.array_equal(C60, D["C"]), "pass mark 60 does not reproduce the stored gold labels"
assert np.array_equal(gold_at_passmark(D, 60, tol=0.0), D["C"])
picks = An.draws(B, SEED)
ana = D["ana"]
figA = np.broadcast_to(D["fig"][:, None], D["C"].shape)

# score distribution near the thresholds (figure attempts, analysis pairs, task 63 uses its min score)
mins = np.array([[min(s) if (s is not None and len(s)) else np.nan for s in row] for row in D["scores"]])
near = {}
for lo, hi in [(50, 55), (55, 60), (60, 65), (65, 70)]:
    near[f"[{lo},{hi})"] = int(((mins >= lo - 1e-9) & (mins < hi - 1e-9) & figA & ana[:, None]).sum())

res = {"settings": {"pass_marks": PMS, "bootstrap_B": B, "bootstrap_seed": SEED,
                    "bootstrap_unit": "repository (30 clusters)",
                    "strata_in_bootstrap": "LOAO key fixed at full-sample value for that pass mark; strata re-cut per resample (production e4b_profile idx convention)",
                    "order_test": {"cells": "5 verifiers x 5 strata", "estimator": "perpair", "split": "same",
                                   "null": "within-pair permutation", "n_perm": N_PERM, "seed": PERM_SEED},
                    "table1B": "production scaffold_within_judge_model, publication bootstrap 2000 draws seed 7",
                    "task63": "two stored scores (one per figure); relabelled with the AND rule (both >= pass mark), as the stored label at 60",
                    "figure_attempts_by_min_score_analysis_pairs": near},
       "by_passmark": {}}
base_bt = None
store = {}
for pm in PMS:
    Cp = gold_at_passmark(D, pm)
    ch = Cp != C60
    r = {}
    r["relabelled_attempts_all408"] = int(ch.sum())
    r["relabelled_attempts_404"] = int(ch[ana].sum())
    r["wrong_to_correct_404"] = int((ch & Cp)[ana].sum())
    r["correct_to_wrong_404"] = int((ch & ~Cp)[ana].sum())
    r["task63_relabelled_404"] = int(ch[ana & (D["task"] == "63")].sum())
    r["pairs_changing_solved_status_404"] = int((Cp.any(1) != C60.any(1))[ana].sum())
    c = Cp[ana]
    r["correct_share_all"] = c.mean()
    r["correct_share_figure"] = c[D["fig"][ana]].mean()
    m = An.point(Cp)
    bt = An.boot(Cp, picks)
    store[pm] = (m, bt)
    r["table1"] = {VN[v]: {"eta": m["eta"][v], "alpha": m["alpha"][v],
                           "alpha_ci": q(bt["alpha"][:, v]), "margin": m["eta"][v] - m["alpha"][v]}
                   for v in range(5)}
    r["forfeiture_K10"] = {VN[v]: {"est": m["forf"][v], "ci": q(bt["forf"][:, v]), "pred": m["pred"][v]}
                           for v in (IV3, IV4, IV1)}
    r["strata"] = {"stratum_solve_rate": m["p"],
                   "stratum_sizes": [len(s) for s in m["strata"]]}
    for wi, v in enumerate(bt["which"]):
        r["strata"][VN[v]] = {"measured_by_stratum": m["meas"][v], "predicted_by_stratum": m["predS"][v],
                              "hardest": m["hard"][v], "hardest_ci": q(bt["hard"][:, wi]),
                              "easiest": m["easy"][v], "easiest_ci": q(bt["easy"][:, wi]),
                              "hard_minus_easy": m["hard"][v] - m["easy"][v],
                              "hard_minus_easy_ci": q(bt["diff"][:, wi]),
                              "slope": m["slope"][v], "slope_ci": q(bt["slope"][:, wi]),
                              "slope_predicted": m["slope_pred"][v]}
    r["order_test"] = order_test(Cp, An, D, n_perm=N_PERM, seed=PERM_SEED)
    r["table1B_production"] = table1b(D, Cp)
    res["by_passmark"][str(pm)] = r
    print(f"pm {pm} done [{time.time()-t0:.0f}s]", flush=True)

# paired differences against pass mark 60 (same bootstrap draws)
m60, b60 = store[60]
for pm in PMS:
    if pm == 60:
        continue
    m, bt = store[pm]
    dd = {}
    for v in (IV3, IV4, IV1):
        dd[f"forfeiture|{VN[v]}"] = {"est": m["forf"][v] - m60["forf"][v],
                                     "ci": q(bt["forf"][:, v] - b60["forf"][:, v])}
        dd[f"alpha|{VN[v]}"] = {"est": m["alpha"][v] - m60["alpha"][v],
                                "ci": q(bt["alpha"][:, v] - b60["alpha"][:, v])}
    for wi, v in enumerate(bt["which"]):
        dd[f"slope|{VN[v]}"] = {"est": m["slope"][v] - m60["slope"][v],
                                "ci": q(bt["slope"][:, wi] - b60["slope"][:, wi])}
    res["by_passmark"][str(pm)]["minus_pm60"] = dd

json.dump(r4(res), open(f"{OUT}/passmark_results.json", "w"), indent=1)

# compact table
print("\npm  relab  w->c  c->w | a3   a4   a1   | e3   e4  | F3 [ci]            F4 [ci]            F1 [ci]")
for pm in PMS:
    r = res["by_passmark"][str(pm)]
    t = r["table1"]; f = r["forfeiture_K10"]
    print(f"{pm}  {r['relabelled_attempts_404']:5d} {r['wrong_to_correct_404']:5d} {r['correct_to_wrong_404']:5d} | "
          f"{t[VN[2]]['alpha']:.3f} {t[VN[3]]['alpha']:.3f} {t[VN[0]]['alpha']:.3f} | {t[VN[2]]['eta']:.3f} {t[VN[3]]['eta']:.3f} | "
          + "  ".join(f"{f[VN[v]]['est']:.3f} [{f[VN[v]]['ci'][0]:.3f},{f[VN[v]]['ci'][1]:.3f}]" for v in (2, 3, 0)))
for pm in PMS:
    r = res["by_passmark"][str(pm)]
    s = r["strata"]
    print(pm, "p", np.round(s["stratum_solve_rate"], 3), " | ".join(
        f"{VN[v][:6]} hard {s[VN[v]]['hardest']:.3f} easy {s[VN[v]]['easiest']:.3f} "
        f"h-e {s[VN[v]]['hard_minus_easy']:.3f} [{s[VN[v]]['hard_minus_easy_ci'][0]:.3f},{s[VN[v]]['hard_minus_easy_ci'][1]:.3f}] "
        f"slope {s[VN[v]]['slope']:.3f} [{s[VN[v]]['slope_ci'][0]:.3f},{s[VN[v]]['slope_ci'][1]:.3f}] pred {s[VN[v]]['slope_predicted']:.3f}"
        for v in (2, 3, 0)))
    o = r["order_test"]
    print("   order", round(o["mean_diff"], 4), np.round(o["null_95"], 4), o["inside"])
    print("   T1B", {k[:30]: (round(v["delta_alpha"]["est"], 3), np.round(v["delta_alpha"]["ci"], 3).tolist(),
                           round(v["delta_eta"]["est"], 3)) for k, v in r["table1B_production"].items()})
print(f"done [{time.time()-t0:.0f}s]")
