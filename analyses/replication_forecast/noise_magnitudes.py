"""Analysis B: magnitudes (not just signs) under gold-label noise.

Flips are drawn with exactly the seeds and flip code of
analyses/ws1_labels/noise.py (base seed 20261120, rng = default_rng([base,
condition_id, replicate]), flips drawn first), so every flipped log here is
the same flipped log ws1 analysed; ws1 reported medians and pass shares, this
reports means and 2.5/97.5% seed quantiles of the magnitudes.

  symmetric, all tasks:  each of the 4,080 labels flipped independently with prob f
                         (ws1 condition ids 9, 10, 12 for f = 0.05, 0.10, 0.20)
  directional:           a share g of the gold-wrong attempts accepted by at least one
                         LLM judge (v3 or v4), analysis pairs, all tasks, relabelled
                         correct, exactly round(g * pool) of them
                         (ws1 condition ids 25, 26, 27 for g = 0.10, 0.25, 0.40)

Verifier verdicts are held fixed. Strata are recomputed from the flipped labels
(LOAO key on flipped gold, all 408 pairs, restricted to 404).
"""
import json

import numpy as np

from common import *

N_SEED = 200
BASE_SEED = 20261120
SYM = {0.05: 9, 0.10: 10, 0.20: 12}
DIR = {0.10: 25, 0.25: 26, 0.40: 27}

D = load()
An = Analysis(D)
C0 = D["C"].copy()
ana = D["ana"]
Aj = (D["A"][IV3] | D["A"][IV4]) & ana[:, None]
pool = Aj & ~C0
pool_idx = np.flatnonzero(pool)

QTY = []
for v in (IV3, IV4, IV1):
    QTY += [f"alpha|{VN[v]}", f"eta|{VN[v]}", f"forf|{VN[v]}", f"hard|{VN[v]}", f"easy|{VN[v]}",
            f"hard_minus_easy|{VN[v]}", f"slope|{VN[v]}"]
QTY += ["correct_share"]


KEY0 = loao_key(C0, D["task"])[ana]


def fixed_strata(Cn):
    """Hardest / easiest / slope with strata held at the logged-label key."""
    c = Cn[ana]
    AC = An.A & c[None]
    nref = replay(AC)
    sts = strata_of(KEY0)
    p = np.array([c[st].mean() for st in sts])
    o = {}
    for v in (IV3, IV4, IV1):
        mm = np.array([1 - An.n_real[v, st].sum() / nref[v, st].sum() for st in sts])
        o[f"hard_fixed|{VN[v]}"] = mm[0]; o[f"easy_fixed|{VN[v]}"] = mm[-1]
        o[f"hard_minus_easy_fixed|{VN[v]}"] = mm[0] - mm[-1]; o[f"slope_fixed|{VN[v]}"] = ols_slope(p, mm)
    return o


def flat(m):
    o = {}
    for v in (IV3, IV4, IV1):
        n = VN[v]
        o[f"alpha|{n}"] = m["alpha"][v]; o[f"eta|{n}"] = m["eta"][v]
        o[f"forf|{n}"] = m["forf"][v]; o[f"hard|{n}"] = m["hard"][v]; o[f"easy|{n}"] = m["easy"][v]
        o[f"hard_minus_easy|{n}"] = m["hard"][v] - m["easy"][v]; o[f"slope|{n}"] = m["slope"][v]
    o["correct_share"] = m["correct_share"]
    return o


def summ(reps):
    out = {}
    for k in [k for k in reps[0] if k in QTY or "_fixed|" in k]:
        x = np.array([r[k] for r in reps], float)
        out[k] = {"mean": float(np.nanmean(x)), "p2.5": float(np.nanquantile(x, .025)),
                  "p97.5": float(np.nanquantile(x, .975)), "median": float(np.nanmedian(x))}
    # sign checks, for reference against ws1
    for v in (IV3, IV4, IV1):
        n = VN[v]
        ok = [(r[f"hard|{n}"] > r[f"easy|{n}"]) and (r[f"slope|{n}"] < 0) for r in reps]
        out[f"share_regressive|{n}"] = float(np.mean(ok))
    return out


base = flat(An.point(C0))
res = {"settings": {"n_seeds": N_SEED, "base_seed": BASE_SEED,
                    "seed_rule": "np.random.default_rng([base_seed, condition_id, replicate]); flips drawn first (identical flipped logs to ws1_labels/noise.py)",
                    "symmetric_condition_ids": {str(k): v for k, v in SYM.items()},
                    "directional_condition_ids": {str(k): v for k, v in DIR.items()},
                    "directional_pool": "gold-wrong attempts accepted by v3 or v4, 404 analysis pairs, all tasks",
                    "directional_pool_size": int(pool.sum()),
                    "strata": "recomputed from flipped labels"},
       "baseline": base, "symmetric_all_tasks": {}, "directional_false_accept_to_correct": {}}

# logged counts for the analytic symmetric relation
C = C0[ana]
A = An.A
Ntot = C.size
Co, Wo = int(C.sum()), int((~C).sum())
for f, cid in SYM.items():
    reps = []
    for s in range(N_SEED):
        rng = np.random.default_rng([BASE_SEED, cid, s])
        Cn = C0 ^ (rng.random(C0.shape) < f)
        reps.append(flat(An.point(Cn)))
    out = summ(reps)
    # analytic relations, flips independent of verdicts
    rel = {}
    for v in (IV3, IV4, IV1):
        X = int((A[v] & C).sum()); Y = int((A[v] & ~C).sum())       # accepts among logged correct / wrong
        eta0, al0 = X / Co, Y / Wo
        # forward: adding noise f to the logged labels (treated as truth)
        fwd_alpha = ((1 - f) * Y + f * X) / ((1 - f) * Wo + f * Co)
        fwd_eta = ((1 - f) * X + f * Y) / ((1 - f) * Co + f * Wo)
        # backward: if the logged labels already carry symmetric noise f, the clean rates
        Ct = (Co - f * Ntot) / (1 - 2 * f); Wt = Ntot - Ct
        a_ = ((1 - f) * X - f * Y) / (1 - 2 * f); b_ = ((1 - f) * Y - f * X) / (1 - 2 * f)
        rel[VN[v]] = {"logged_alpha": al0, "logged_eta": eta0,
                      "forward_expected_alpha_hat": fwd_alpha, "forward_expected_eta_hat": fwd_eta,
                      "forward_alpha_inflation": fwd_alpha - al0,
                      "backward_true_alpha_if_logged_labels_have_noise_f": b_ / Wt,
                      "backward_true_eta_if_logged_labels_have_noise_f": a_ / Ct,
                      "backward_alpha_overstatement": al0 - b_ / Wt,
                      "backward_true_correct_share": Ct / Ntot}
    out["analytic_relation"] = rel
    res["symmetric_all_tasks"][str(f)] = out
    print(f"sym f={f}: " + " | ".join(
        f"{VN[v][:6]} a {out[f'alpha|{VN[v]}']['mean']:.3f} e {out[f'eta|{VN[v]}']['mean']:.3f} "
        f"W {out[f'forf|{VN[v]}']['mean']:.3f} h {out[f'hard|{VN[v]}']['mean']:.3f} "
        f"e {out[f'easy|{VN[v]}']['mean']:.3f} s {out[f'slope|{VN[v]}']['mean']:.3f}" for v in (2, 3, 0)), flush=True)

for g, cid in DIR.items():
    k = int(round(g * len(pool_idx)))
    reps = []
    for s in range(N_SEED):
        rng = np.random.default_rng([BASE_SEED, cid, s])
        Cn = C0.copy().ravel()
        chs = rng.choice(pool_idx, size=k, replace=False)
        Cn[chs] = ~Cn[chs]
        Cn = Cn.reshape(C0.shape)
        o = flat(An.point(Cn)); o.update(fixed_strata(Cn))
        reps.append(o)
    out = summ(reps)
    out["n_relabelled"] = k
    res["directional_false_accept_to_correct"][str(g)] = out
    print(f"dir g={g} (k={k}): " + " | ".join(
        f"{VN[v][:6]} a {out[f'alpha|{VN[v]}']['mean']:.3f} e {out[f'eta|{VN[v]}']['mean']:.3f} "
        f"W {out[f'forf|{VN[v]}']['mean']:.3f} h {out[f'hard|{VN[v]}']['mean']:.3f} "
        f"e {out[f'easy|{VN[v]}']['mean']:.3f} s {out[f'slope|{VN[v]}']['mean']:.3f}" for v in (2, 3, 0)), flush=True)

# opposite direction (secondary): a share g of judge-ACCEPTED gold-CORRECT attempts relabelled wrong
# (ws1 condition ids 28, 29, 30); this is the direction that would make measured forfeiture an understatement
pool2_idx = np.flatnonzero(Aj & C0)
res["settings"]["opposite_pool"] = "gold-correct attempts accepted by v3 or v4, 404 pairs, all tasks"
res["settings"]["opposite_pool_size"] = int(len(pool2_idx))
res["directional_true_accept_to_wrong"] = {}
for g, cid in {0.10: 28, 0.25: 29, 0.40: 30}.items():
    k = int(round(g * len(pool2_idx)))
    reps = []
    for s in range(N_SEED):
        rng = np.random.default_rng([BASE_SEED, cid, s])
        Cn = C0.copy().ravel()
        chs = rng.choice(pool2_idx, size=k, replace=False)
        Cn[chs] = ~Cn[chs]
        Cn = Cn.reshape(C0.shape)
        o = flat(An.point(Cn)); o.update(fixed_strata(Cn))
        reps.append(o)
    out = summ(reps); out["n_relabelled"] = k
    res["directional_true_accept_to_wrong"][str(g)] = out
    print(f"opp g={g} (k={k}): " + " | ".join(
        f"{VN[v][:6]} a {out[f'alpha|{VN[v]}']['mean']:.3f} e {out[f'eta|{VN[v]}']['mean']:.3f} "
        f"W {out[f'forf|{VN[v]}']['mean']:.3f} h {out[f'hard|{VN[v]}']['mean']:.3f} "
        f"e {out[f'easy|{VN[v]}']['mean']:.3f} s {out[f'slope|{VN[v]}']['mean']:.3f}" for v in (2, 3, 0)), flush=True)

# largest symmetric noise rate consistent with the logged rates (backward eta_true <= 1 and alpha_true >= 0)
fmax = {}
for v in (IV3, IV4, IV1):
    X = int((A[v] & C).sum()); Y = int((A[v] & ~C).sum())
    fs = np.linspace(0, 0.3, 30001)
    Ct = (Co - fs * Ntot) / (1 - 2 * fs)
    a_ = ((1 - fs) * X - fs * Y) / (1 - 2 * fs)
    ok = (a_ / Ct <= 1 + 1e-12) & (Ct > 0)
    # first f at which eta_true would exceed 1
    bad = np.flatnonzero(~ok)
    fmax[VN[v]] = float(fs[bad[0]]) if len(bad) else None
res["symmetric_feasibility"] = {"note": "smallest symmetric flip rate f at which inverting the logged rates gives a true sensitivity above 1 (i.e. symmetric, verdict-independent noise at or above this rate cannot have produced the logged table)",
                                "f_at_which_true_eta_exceeds_1": fmax}
print("feasibility", fmax)

# cross-check medians against ws1 (same flipped logs)
try:
    w = json.load(open(f"{AAMAS}/rebuttal_2026-11/analyses/ws1_labels/noise_results.json"))
    chk = []
    pairs_ = [("symmetric_all_tasks", "0.1", w["symmetric"]["all_tasks"]["0.1"]["quantiles"]),
              ("directional_false_accept_to_correct", "0.25",
               w["directional"]["false_accept_to_correct|all_tasks"]["0.25"]["quantiles"])]
    for sec, lev, wq in pairs_:
        for mine, theirs in ((f"forf|{VN[IV3]}", f"forf|{VN[IV3]}"), (f"alpha|{VN[IV4]}", f"alpha|{VN[IV4]}"),
                             (f"slope|{VN[IV3]}", f"slope_recomputed|{VN[IV3]}"),
                             (f"hard|{VN[IV3]}", f"hard_recomputed|{VN[IV3]}")):
            a = res[sec][lev][mine]["median"]; b = wq[theirs]["median"]
            chk.append({"cond": f"{sec}|{lev}", "qty": mine, "mine_median": a, "ws1_median": b,
                        "match": abs(a - b) < 6e-5})
    res["crosscheck_vs_ws1_medians"] = chk
    print("cross-check vs ws1:", all(c["match"] for c in chk), chk)
except Exception as e:  # noqa: BLE001
    res["crosscheck_vs_ws1_medians"] = f"failed: {e}"
    print("cross-check failed", e)

json.dump(r4(res), open(f"{OUT}/noise_results.json", "w"), indent=1)
