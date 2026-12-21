"""Steps 2 and 3: random symmetric and directional gold-label flips.

Each replicate flips gold labels, then recomputes every C1-C4 quantity with
the verifier decisions held fixed (verifier stopping times are label-free; only
eta/alpha, the reference arm and the strata see the gold label).

Order-test null per replicate: M_PERM within-pair permutations (cheaper than the
1000 used for the unflipped log; the 95% interval from 100 draws is coarse).
"""
import json
import sys
import time

import numpy as np

from lib import *

N_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 200
M_PERM = 100
BASE_SEED = 20261120

D = load()
des = Design(D)
C0 = D["C"].copy()
ana = D["ana"]
P = int(ana.sum())
key0 = des.key(C0)
fig_full = np.broadcast_to(D["fig"][:, None], C0.shape)
elig_full = D["elig"]
Aj = (D["A"][2] | D["A"][3]) & ana[:, None]       # accepted by either judge (analysis pairs)


def flat(m):
    """Flatten one metrics() result into named scalars."""
    o = {}
    for v, n in enumerate(VNAMES):
        o[f"eta|{n}"] = m["eta"][v]; o[f"alpha|{n}"] = m["alpha"][v]
        o[f"margin|{n}"] = m["margin"][v]; o[f"forf|{n}"] = m["forf"][v]
        o[f"forf_solved|{n}"] = m["forf_solved"][v]
        o[f"forf_solved_minus_pred|{n}"] = m["forf_solved"][v] - m["pred_solved"][v]
        for kn in ("recomputed", "fixed"):
            r = m["strata_" + kn]
            o[f"hard_{kn}|{n}"] = r["hard"][v]; o[f"easy_{kn}|{n}"] = r["easy"][v]
            o[f"slope_{kn}|{n}"] = r["slope_meas"][v]
            o[f"slope_pred_{kn}|{n}"] = r["slope_pred"][v]
    for i, n in enumerate(T1B_NAMES):
        o[f"dalpha|{n}"] = m["dalpha"][i]
    o["correct_share"] = m["correct_share"]
    for kn in ("recomputed", "fixed"):
        r = m["strata_" + kn]
        o[f"order_diff_{kn}"] = r["order_diff"]
        o[f"order_null_lo_{kn}"] = r["null_lo"]; o[f"order_null_hi_{kn}"] = r["null_hi"]
        o[f"order_inside_{kn}"] = float(r["order_inside"])
    return o


def holds(o):
    h = {}
    h["C1_all_margins_pos"] = all(o[f"margin|{n}"] > 0 for n in VNAMES)
    for n in VNAMES:
        h[f"C1_margin_pos|{n}"] = o[f"margin|{n}"] > 0
    h["C2_all_dalpha_pos"] = all(o[f"dalpha|{n}"] > 0 for n in T1B_NAMES)
    for n in T1B_NAMES:
        h[f"C2_dalpha_pos|{n}"] = o[f"dalpha|{n}"] > 0
    for kn in ("recomputed", "fixed"):
        allv = True
        for n in VNAMES:
            ok = (o[f"hard_{kn}|{n}"] > o[f"easy_{kn}|{n}"]) and (o[f"slope_{kn}|{n}"] < 0)
            h[f"C3_{kn}|{n}"] = ok
            allv &= ok
        h[f"C3_all5_{kn}"] = allv
        h[f"C3_judges_{kn}"] = all(h[f"C3_{kn}|{VNAMES[v]}"] for v in JUDGES)
        h[f"C4_inside_null_{kn}"] = bool(o[f"order_inside_{kn}"])
    h["C4b_solved_pairs_within_0.02_judges_exec"] = all(
        abs(o[f"forf_solved_minus_pred|{VNAMES[v]}"]) <= 0.02 for v in (0, 2, 3))
    return {k: bool(v) for k, v in h.items()}


def summarise(reps):
    keys = reps[0].keys()
    out = {}
    for k in keys:
        x = np.array([r[k] for r in reps], float)
        out[k] = {"median": round(float(np.nanmedian(x)), 4),
                  "p2.5": round(float(np.nanquantile(x, 0.025)), 4),
                  "p97.5": round(float(np.nanquantile(x, 0.975)), 4)}
    return out


RAW = {}


def run(cond_id, flipper, n_seed=N_SEED, cond_name=""):
    reps, hs = [], []
    for s in range(n_seed):
        rng = np.random.default_rng([BASE_SEED, cond_id, s])
        Cn = flipper(rng)
        m = des.metrics(Cn, key_fixed=key0, perms=make_perms(rng, M_PERM, P))
        o = flat(m)
        reps.append(o)
        hs.append(holds(o))
    share = {k: round(float(np.mean([h[k] for h in hs])), 4) for k in hs[0]}
    RAW[cond_name] = {k: np.array([r[k] for r in reps], float) for k in reps[0]}
    return {"n_seeds": n_seed, "quantiles": summarise(reps), "share_holds": share}


def sym(scope_mask, f):
    def fl(rng):
        return C0 ^ (scope_mask & (rng.random(C0.shape) < f))
    return fl


def directed(pool, g):
    idx = np.flatnonzero(pool)
    k = int(round(g * len(idx)))

    def fl(rng):
        Cn = C0.copy().ravel()
        ch = rng.choice(idx, size=k, replace=False)
        Cn[ch] = ~Cn[ch]
        return Cn.reshape(C0.shape)
    return fl


if __name__ == "__main__":
    t0 = time.time()
    res = {"settings": {"n_seeds_per_condition": N_SEED, "order_null_perms_per_replicate": M_PERM,
                        "base_seed": BASE_SEED,
                        "seed_rule": "np.random.default_rng([base_seed, condition_id, replicate])",
                        "primary_strata": "recomputed from flipped labels (LOAO key on flipped gold)"}}
    # baseline (unflipped) with the same M_PERM for comparability
    mb = des.metrics(C0, key_fixed=key0, perms=make_perms(np.random.default_rng(BASE_SEED), M_PERM, P))
    res["baseline"] = {"values": {k: round(float(v), 4) for k, v in flat(mb).items()},
                       "holds": holds(flat(mb))}
    scopes = {"figure_tasks": fig_full,
              "all_tasks": np.ones_like(C0),
              "figure_tasks_output_written_only": fig_full & elig_full}
    F_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    res["symmetric"] = {}
    cid = 0
    for sname, smask in scopes.items():
        res["symmetric"][sname] = {}
        for f in F_GRID:
            cid += 1
            res["symmetric"][sname][str(f)] = run(cid, sym(smask, f), cond_name=f"sym|{sname}|{f}")
            sh = res["symmetric"][sname][str(f)]["share_holds"]
            print(f"{sname:34s} f={f:.2f} C1 {sh['C1_all_margins_pos']:.2f} C2 {sh['C2_all_dalpha_pos']:.2f} "
                  f"C3 {sh['C3_all5_recomputed']:.2f}/{sh['C3_all5_fixed']:.2f} C4 {sh['C4_inside_null_recomputed']:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    # directional
    figm = fig_full & ana[:, None]
    pools = {
        "false_accept_to_correct|all_tasks": Aj & ~C0,
        "false_accept_to_correct|figure_tasks": Aj & ~C0 & figm,
        "judge_true_accept_to_wrong|all_tasks": Aj & C0,
        "correct_to_wrong|all_correct_attempts": C0 & ana[:, None],
    }
    res["directional"] = {"pool_sizes": {k: int(v.sum()) for k, v in pools.items()},
                          "pool_definitions": {
                              "false_accept_to_correct|all_tasks": "gold-wrong attempts accepted by at least one LLM judge (v3 or v4), all tasks",
                              "false_accept_to_correct|figure_tasks": "same, figure tasks only",
                              "judge_true_accept_to_wrong|all_tasks": "gold-correct attempts accepted by at least one LLM judge",
                              "correct_to_wrong|all_correct_attempts": "every gold-correct attempt"}}
    for pname, pool in pools.items():
        res["directional"][pname] = {}
        for g in [0.10, 0.25, 0.40]:
            cid += 1
            res["directional"][pname][str(g)] = run(cid, directed(pool, g), cond_name=f"dir|{pname}|{g}")
            sh = res["directional"][pname][str(g)]["share_holds"]
            print(f"{pname:42s} g={g:.2f} C1 {sh['C1_all_margins_pos']:.2f} C2 {sh['C2_all_dalpha_pos']:.2f} "
                  f"C3 {sh['C3_all5_recomputed']:.2f}/{sh['C3_all5_fixed']:.2f} C4 {sh['C4_inside_null_recomputed']:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(res, open("/home/claude/rb/out/ws1_labels/noise_results.json", "w"), indent=1)
    import pickle
    pickle.dump(RAW, open("/home/claude/rb/out/ws1_labels/noise_raw.pkl", "wb"))
    print("done", time.time() - t0)
