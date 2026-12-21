"""Analysis C: forecast the registered E12 replication (2,040 fresh attempts by a1
and a2, same 102 tasks, logged about a week after the main log) from the main
log alone, then compare with what E12 measured.

Forecast for pair (a, t), verifier v: expected attempts under v and under the
reference from the SAME pair's main-log counts, assay_metrics.
expected_attempts_unbiased(s, n=10, cap=10); cell forecast = 1 - sum E_q / sum E_r.
E12 measured: stop-at-first-accept replay of E12's own attempts in logged order.
Strata: the main log's LOAO key (other agents' main-log solve rate on the task,
computed on all 408 main pairs), restricted to the analysed pairs, stable sort,
5 strata. Nothing from E12 enters the forecast or the strata.
Pair set: a1/a2 pairs with every verdict defined in BOTH logs.
"""
import json

import numpy as np

from common import *

B = 4000
SEED = 20261122

D1 = load(MAIN_LOG)
D2 = load(E12_LOG)
assert len(D2["rows"]) == 2040
assert set(D2["agent"]) == {"a1", "a2"} and len(D2["pairs"]) == 204
key_main_all = loao_key(D1["C"], D1["task"])           # 408 main pairs, main gold
pos1 = {k: i for i, k in enumerate(D1["pairs"])}
pos2 = {k: i for i, k in enumerate(D2["pairs"])}
pairs = [k for k in D2["pairs"] if k in pos1 and D1["ana"][pos1[k]] and D2["ana"][pos2[k]]]
dropped = [k for k in D2["pairs"] if k not in pairs]
i1 = np.array([pos1[k] for k in pairs]); i2 = np.array([pos2[k] for k in pairs])
C1, A1 = D1["C"][i1], D1["A"][:, i1]
C2, A2 = D2["C"][i2], D2["A"][:, i2]
key = key_main_all[i1]
repo = np.array([PUB[k[1]] for k in pairs])
agent = np.array([k[0] for k in pairs])
P = len(pairs)
V = len(VKEYS)

Eq = ETAB[A1.sum(-1)]                       # (V,P) forecast, verifier
Er = ETAB[(A1 & C1[None]).sum(-1)]          # (V,P) forecast, reference
n2 = replay(A2); nr2 = replay(A2 & C2[None])        # E12 measured
n1 = replay(A1); nr1 = replay(A1 & C1[None])        # main-log measured, same pairs (context)
Eq2 = ETAB[A2.sum(-1)]; Er2 = ETAB[(A2 & C2[None]).sum(-1)]   # E12 in-sample prediction (context)


def cells(idx):
    """Strata re-cut on the key order of idx; returns forecast, measured (V,S)."""
    order = np.argsort(key[idx], kind="stable")
    sts = [idx[st] for st in np.array_split(order, S)]
    f = np.array([[1 - Eq[v, st].sum() / Er[v, st].sum() for st in sts] for v in range(V)])
    m = np.array([[1 - n2[v, st].sum() / nr2[v, st].sum() if nr2[v, st].sum() > 0 else np.nan
                   for st in sts] for v in range(V)])
    p_main = np.array([C1[st].mean() for st in sts]); p_e12 = np.array([C2[st].mean() for st in sts])
    return f, m, p_main, p_e12, sts


def summary(idx):
    f, m, p1_, p2_, sts = cells(idx)
    g = (m - f).ravel()
    ok = np.isfinite(g)
    whole_f = 1 - Eq[:, idx].sum(1) / Er[:, idx].sum(1)
    whole_m = 1 - n2[:, idx].sum(1) / nr2[:, idx].sum(1)
    return dict(f=f, m=m, p_main=p1_, p_e12=p2_, sts=sts,
                mean_gap=float(np.mean(g[ok])), rms=float(np.sqrt(np.mean(g[ok] ** 2))),
                slope=ols_slope(f.ravel()[ok], m.ravel()[ok]),
                corr=float(np.corrcoef(f.ravel()[ok], m.ravel()[ok])[0, 1]),
                whole_f=whole_f, whole_m=whole_m, whole_gap=whole_m - whole_f)


full = summary(np.arange(P))
reps = sorted(set(repo))
members = {r: np.flatnonzero(repo == r) for r in reps}
rng = np.random.default_rng(SEED)
bmg, bwg, brms, bslope, bcorr = [], [], [], [], []
brate = []
for _ in range(B):
    pick = rng.integers(0, len(reps), len(reps))
    idx = np.concatenate([members[reps[k]] for k in pick])
    s = summary(idx)
    bmg.append(s["mean_gap"]); bwg.append(s["whole_gap"]); brms.append(s["rms"])
    bslope.append(s["slope"]); bcorr.append(s["corr"])
    # rate differences E12 - main on the same resample
    c1, c2 = C1[idx], C2[idx]
    a1_, a2_ = A1[:, idx], A2[:, idx]
    brate.append(np.concatenate([
        (a2_ & ~c2[None]).sum((1, 2)) / (~c2).sum() - (a1_ & ~c1[None]).sum((1, 2)) / (~c1).sum(),
        (a2_ & c2[None]).sum((1, 2)) / c2.sum() - (a1_ & c1[None]).sum((1, 2)) / c1.sum(),
        [c2.mean() - c1.mean()]]))
bwg = np.array(bwg); brate = np.array(brate)

res = {"settings": {"bootstrap_B": B, "bootstrap_seed": SEED, "bootstrap_unit": "repository (30)",
                    "pairs_analysed": P, "pairs_dropped": [list(k) for k in dropped],
                    "drop_rule": "pair lacks a verdict in either log (main: a1/61, a2/66, a2/75; E12: a2/12, a2/66, a2/98)",
                    "strata": "main-log LOAO key (all 408 main pairs), stable sort, 5 strata; key fixed, strata re-cut per resample",
                    "forecast": "expected_attempts_unbiased on the same pair's 10 main-log attempts, cap 10",
                    "measured": "E12 attempts replayed in logged order, cap 10"}}
res["cells"] = {
    "mean_gap_measured_minus_forecast": full["mean_gap"], "mean_gap_ci": q(bmg),
    "rms_gap": full["rms"], "rms_ci": q(brms),
    "ols_slope_measured_on_forecast": full["slope"], "slope_ci": q(bslope),
    "pearson_r": full["corr"], "pearson_r_ci": q(bcorr),
    "stratum_solve_rate_main": full["p_main"], "stratum_solve_rate_e12": full["p_e12"],
    "stratum_sizes": [len(s) for s in full["sts"]],
    "forecast_by_stratum": {VN[v]: full["f"][v] for v in range(V)},
    "e12_measured_by_stratum": {VN[v]: full["m"][v] for v in range(V)}}
res["whole_log"] = {VN[v]: {"forecast": full["whole_f"][v], "e12_measured": full["whole_m"][v],
                            "gap": full["whole_gap"][v], "gap_ci": q(bwg[:, v]),
                            "main_log_measured_same_pairs": 1 - n1[v].sum() / nr1[v].sum(),
                            "e12_in_sample_predicted": 1 - Eq2[v].sum() / Er2[v].sum()}
                    for v in range(V)}
# per-stratum forecast vs measured hard/easy and slopes for the judges and exec
res["strata_summary"] = {}
for v in (IV3, IV4, IV1):
    res["strata_summary"][VN[v]] = {
        "forecast_hardest": full["f"][v][0], "e12_hardest": full["m"][v][0],
        "forecast_easiest": full["f"][v][-1], "e12_easiest": full["m"][v][-1],
        "forecast_slope_on_main_p": ols_slope(full["p_main"], full["f"][v]),
        "e12_slope_on_e12_p": ols_slope(full["p_e12"], full["m"][v])}
# rates, a1+a2, same pairs, both logs
rates = {}
for v in range(V):
    rates[VN[v]] = {
        "main_eta": (A1[v] & C1).sum() / C1.sum(), "main_alpha": (A1[v] & ~C1).sum() / (~C1).sum(),
        "e12_eta": (A2[v] & C2).sum() / C2.sum(), "e12_alpha": (A2[v] & ~C2).sum() / (~C2).sum(),
        "alpha_diff_e12_minus_main_ci": q(brate[:, v]), "eta_diff_e12_minus_main_ci": q(brate[:, V + v])}
    rates[VN[v]]["alpha_diff"] = rates[VN[v]]["e12_alpha"] - rates[VN[v]]["main_alpha"]
    rates[VN[v]]["eta_diff"] = rates[VN[v]]["e12_eta"] - rates[VN[v]]["main_eta"]
res["rates_a1a2"] = rates
res["correct_share"] = {"main": C1.mean(), "e12": C2.mean(), "diff_ci": q(brate[:, -1]),
                        **{f"main|{a}": C1[agent == a].mean() for a in ("a1", "a2")},
                        **{f"e12|{a}": C2[agent == a].mean() for a in ("a1", "a2")}}
ps1, ps2 = C1.mean(1), C2.mean(1)
from scipy.stats import spearmanr  # noqa: E402
res["pair_solve_rate_agreement"] = {
    "pearson_all": float(np.corrcoef(ps1, ps2)[0, 1]),
    "spearman_all": float(spearmanr(ps1, ps2).correlation),
    **{f"pearson|{a}": float(np.corrcoef(ps1[agent == a], ps2[agent == a])[0, 1]) for a in ("a1", "a2")},
    "pairs_never_solved_main": int((ps1 == 0).sum()), "pairs_never_solved_e12": int((ps2 == 0).sum()),
    "never_solved_in_both": int(((ps1 == 0) & (ps2 == 0)).sum()),
    "solved_in_e12_but_never_in_main": int(((ps1 == 0) & (ps2 > 0)).sum()),
    "solved_in_main_but_never_in_e12": int(((ps1 > 0) & (ps2 == 0)).sum())}
# ---- exchangeability null: pool each pair's 20 attempts (10 main + 10 E12), split at random
# into a 'main' ten (forecast) and an 'E12' ten (measured, in the drawn order); 1,000 splits.
# Under H0 (E12 attempts are fresh draws from the same per-pair distribution as the main log,
# no drift between logs, no order effect) this is the distribution of the forecast gap.
N_SPLIT = 1000
SPLIT_SEED = 20261124
Cp = np.concatenate([C1, C2], 1)
Ap = np.concatenate([A1, A2], 2)
rng = np.random.default_rng(SPLIT_SEED)
order0 = np.argsort(key, kind="stable")
sts0 = np.array_split(order0, S)
nm, nr_, nw = [], [], []
for _ in range(N_SPLIT):
    perm = np.argsort(rng.random((P, 2 * N)), axis=1)
    rr = np.arange(P)[:, None]
    c = Cp[rr, perm]; a = Ap[:, rr, perm]
    cf, af = c[:, :N], a[:, :, :N]; cm, am_ = c[:, N:], a[:, :, N:]
    eq = ETAB[af.sum(-1)]; er = ETAB[(af & cf[None]).sum(-1)]
    nn = replay(am_); nref_ = replay(am_ & cm[None])
    f = np.array([[1 - eq[v, st].sum() / er[v, st].sum() for st in sts0] for v in range(V)])
    m = np.array([[1 - nn[v, st].sum() / nref_[v, st].sum() for st in sts0] for v in range(V)])
    g = (m - f).ravel()
    nm.append(g.mean()); nr_.append(np.sqrt((g ** 2).mean()))
    nw.append((1 - nn.sum(1) / nref_.sum(1)) - (1 - eq.sum(1) / er.sum(1)))
nm, nr_, nw = np.array(nm), np.array(nr_), np.array(nw)
pv = lambda null, obs: float(min(1.0, 2 * min((null <= obs).mean(), (null >= obs).mean())))
res["exchangeability_null"] = {
    "n_splits": N_SPLIT, "seed": SPLIT_SEED,
    "note": "each pair's 20 attempts (main + E12) randomly split 10/10; forecast from one ten, measured on the other; strata fixed at the main-log key",
    "mean_gap_null_95": q(nm), "mean_gap_p": pv(nm, full["mean_gap"]),
    "rms_null_mean": float(nr_.mean()), "rms_null_95": q(nr_),
    "rms_p_upper": float((nr_ >= full["rms"]).mean()),
    "whole_log_gap_null_95": {VN[v]: q(nw[:, v]) for v in range(V)},
    "whole_log_gap_p": {VN[v]: pv(nw[:, v], full["whole_gap"][v]) for v in range(V)}}
print("exchangeability null", json.dumps(r4(res["exchangeability_null"])))

json.dump(r4(res), open(f"{OUT}/e12_results.json", "w"), indent=1)

print("pairs", P, "dropped", dropped)
c = res["cells"]
print(f"cells: mean gap {c['mean_gap_measured_minus_forecast']:+.4f} {np.round(c['mean_gap_ci'],4)} rms {c['rms_gap']:.4f} "
      f"slope {c['ols_slope_measured_on_forecast']:.3f} {np.round(c['slope_ci'],3)} r {c['pearson_r']:.3f}")
print("p main", np.round(c["stratum_solve_rate_main"], 3), "p e12", np.round(c["stratum_solve_rate_e12"], 3))
for v in range(V):
    w = res["whole_log"][VN[v]]
    print(f"{VN[v]:22s} forecast {w['forecast']:.3f} e12 {w['e12_measured']:.3f} gap {w['gap']:+.3f} {np.round(w['gap_ci'],3)} "
          f"| main same pairs {w['main_log_measured_same_pairs']:.3f} e12 in-sample pred {w['e12_in_sample_predicted']:.3f}")
    print("    forecast", np.round(full["f"][v], 3), " e12", np.round(full["m"][v], 3))
for v in range(V):
    r = rates[VN[v]]
    print(f"{VN[v]:22s} eta {r['main_eta']:.3f}->{r['e12_eta']:.3f}  alpha {r['main_alpha']:.3f}->{r['e12_alpha']:.3f} "
          f"diff {r['alpha_diff']:+.3f} {np.round(r['alpha_diff_e12_minus_main_ci'],3)}")
print(res["correct_share"]); print(res["pair_solve_rate_agreement"]); print(res["strata_summary"])
