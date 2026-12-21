"""(B) Value accounting: how much of measured forfeiture is lost value vs moved budget.

Part 1 (per pair, K=10, no shared budget): stop-and-ship on the 10 logged attempts, verifier vs reference
(accept AND correct). Correct shipments lost to false accepts, wrong shipments, forfeited attempts, split by
pair type: (N) no correct attempt in ten; (C0) >=1 correct attempt but the verifier accepts none of them, so the
reference would not ship either; (C1) the reference ships a correct artifact.

Part 2 (shared budget): replay Rotation (round robin over open pairs, cap 10/pair, per-agent team, budget B
attempts/pair, logged task order) and Uniform (B attempts per pair, no sharing) for B in {2,3,5} and 10.
Arms: reference; 'noc' = the verifier's false accepts kept only on no-correct pairs (A on N pairs, A&C elsewhere);
verifier. Y_noc - Y_ref = effect of false accepts that only move budget; Y_v - Y_noc = effect of false accepts
on pairs that hold a correct attempt.
CIs: 95% cluster bootstrap over the 30 repositories, B_BOOT resamples, seed SEED.
"""
import json, numpy as np
from common import *

B_BOOT = 2000
SEED = 11
K = 10
BUDGETS = [2, 3, 5, 10]
D = load("fi")
C, A, agent, repo = D["C"], D["A"], D["agent"], D["repo"]
P = len(C)


def first_accept(acc):
    hit = acc.any(1)
    f = np.where(hit, acc.argmax(1) + 1, K)  # attempts consumed (1-based first accept, else K)
    return hit, f


def per_pair(Cm, Am):
    hit, n = first_accept(Am)
    rows = np.arange(len(Cm))
    shipc = hit & Cm[rows, np.where(hit, n - 1, 0)]
    shipw = hit & ~shipc
    hr, nr = first_accept(Am & Cm)
    return dict(n=n, nr=nr, shipc=shipc, shipw=shipw, refc=hr)


def rotation_alloc(n_need, budget, order):
    """Attempts each pair receives under round robin (logged order) with total budget; n_need = attempts the
    pair would consume if served to close-or-cap. Matches am.e3_replay(..., 'roundrobin', ...)."""
    n_need = n_need[order]
    tot = 0
    alloc = np.zeros_like(n_need)
    for j in range(1, K + 1):
        active = n_need >= j
        k = int(active.sum())
        if tot + k <= budget:
            alloc += active
            tot += k
        else:
            rem = budget - tot
            idx = np.where(active)[0][:rem]
            alloc[idx] += 1
            tot += rem
            break
    out = np.empty_like(alloc)
    out[order] = alloc
    return out


def team_yield(Cm, Am, budget_per_pair, mode, order=None):
    T = len(Cm)
    order = np.arange(T) if order is None else order
    hit, n = first_accept(Am)
    rows = np.arange(T)
    corr_first = hit & Cm[rows, np.where(hit, n - 1, 0)]
    if mode == "uniform":
        alloc = np.minimum(n, budget_per_pair)
    else:
        alloc = rotation_alloc(n, budget_per_pair * T, order)
    shipped = hit & (alloc >= n)
    return int((shipped & corr_first).sum()), int((shipped & ~corr_first).sum()), int(alloc.sum())


def arms(Cm, Am):
    noc = ~Cm.any(1)
    ref = Am & Cm
    nocarm = np.where(noc[:, None], Am, Am & Cm)
    cfa = np.where(noc[:, None], Am & Cm, Am)  # false accepts only on pairs with a correct attempt
    return {"ref": ref, "noc_fa_only": nocarm, "corr_fa_only": cfa, "verifier": Am}


def main():
    # --- validate the vectorised replay against the authors' e3_replay ---
    for v in ["v4_judge_same_family", "v1_executes"]:
        for a in AGENTS:
            s = agent == a
            for Bp in [2, 3, 5]:
                for mode, m2, caps in [("rotation", "roundrobin", np.full(s.sum(), np.inf)),
                                       ("uniform", "priority", np.full(s.sum(), Bp))]:
                    mine = team_yield(C[s], A[v][s], Bp, mode)
                    theirs = am.e3_replay(C[s], A[v][s], np.arange(s.sum()), caps, m2, Bp * s.sum(), K)
                    assert (mine[0], mine[0] + mine[1], mine[2]) == (theirs["yield"], theirs["shipped"], theirs["spent"]), (v, a, Bp, mode, mine, theirs)
    print("vectorised replay matches am.e3_replay")


    def part1(idx):
        Cm = C[idx]
        has = Cm.any(1)
        res = {}
        for v in VKEYS:
            pp = per_pair(Cm, A[v][idx])
            N = ~has
            C1 = pp["refc"]               # reference ships correct (implies has)
            C0 = has & ~C1
            lost = pp["refc"].astype(int) - pp["shipc"].astype(int)
            forf = pp["nr"] - pp["n"]
            r = {
                "pairs": int(len(idx)), "pairs_no_correct": int(N.sum()), "pairs_C0": int(C0.sum()), "pairs_C1": int(C1.sum()),
                "ref_correct_shipments": int(pp["refc"].sum()),
                "ver_correct_shipments": int(pp["shipc"].sum()),
                "lost_correct_shipments": int(lost.sum()),
                "lost_share_of_ref_correct": float(lost.sum() / max(pp["refc"].sum(), 1)),
                "wrong_shipments_total": int(pp["shipw"].sum()),
                "wrong_shipments_on_no_correct_pairs": int(pp["shipw"][N].sum()),
                "wrong_shipments_on_correct_pairs": int(pp["shipw"][has].sum()),
                "attempts_ver": int(pp["n"].sum()), "attempts_ref": int(pp["nr"].sum()),
                "forfeited_attempts": int(forf.sum()),
                "forfeited_on_no_correct": int(forf[N].sum()),
                "forfeited_on_C0": int(forf[C0].sum()),
                "forfeited_on_C1": int(forf[C1].sum()),
                "forfeiture_all": float(1 - pp["n"].sum() / pp["nr"].sum()),
                "forfeiture_no_correct": float(1 - pp["n"][N].sum() / pp["nr"][N].sum()) if N.any() else float("nan"),
                "forfeiture_has_correct": float(1 - pp["n"][has].sum() / pp["nr"][has].sum()),
                "forfeiture_C1": float(1 - pp["n"][C1].sum() / pp["nr"][C1].sum()) if C1.any() else float("nan"),
            }
            r["share_forfeited_moved_budget"] = float((forf[N].sum() + forf[C0].sum()) / max(forf.sum(), 1))
            r["share_forfeited_on_C1"] = float(forf[C1].sum() / max(forf.sum(), 1))
            r["correct_lost_per_forfeited_attempt_on_C1"] = float(lost.sum() / max(forf[C1].sum(), 1))
            # attempts in the reference arm on C1 pairs that ended in the lost shipments: how many attempts did the
            # lost correct shipments cost the reference?
            r["ref_attempts_per_correct_shipment_overall"] = float(pp["nr"].sum() / max(pp["refc"].sum(), 1))
            res[v] = r
        return res


    def part2(idx, order_seed=None):
        res = {}
        rng = np.random.default_rng(order_seed) if order_seed is not None else None
        for v in VKEYS:
            res[v] = {}
            for Bp in BUDGETS:
                for mode in ["rotation", "uniform"]:
                    tot = {}
                    for a in AGENTS:
                        s = idx[agent[idx] == a]
                        if len(s) == 0:
                            continue
                        Cm, Am = C[s], A[v][s]
                        order = rng.permutation(len(s)) if rng is not None else None
                        for arm, acc in arms(Cm, Am).items():
                            y, w, sp = team_yield(Cm, acc, Bp, mode, order)
                            t = tot.setdefault(arm, [0, 0, 0])
                            t[0] += y; t[1] += w; t[2] += sp
                    res[v][f"{mode}|B{Bp}"] = {arm: {"correct": t[0], "wrong": t[1], "spent": t[2]} for arm, t in tot.items()}
        return res


    def flat(d, prefix=""):
        out = {}
        for k, x in d.items():
            if isinstance(x, dict):
                out.update(flat(x, f"{prefix}{k}/"))
            else:
                out[f"{prefix}{k}"] = x
        return out


    allidx = np.arange(P)
    p1 = part1(allidx)
    p2 = part2(allidx)
    # derived differences for part 2
    def deltas(p2):
        out = {}
        for v, dv in p2.items():
            out[v] = {}
            for key, armd in dv.items():
                ref, noc, cfa, ver = (armd[k]["correct"] for k in ["ref", "noc_fa_only", "corr_fa_only", "verifier"])
                out[v][key] = {"ref_minus_ver": ref - ver,
                               "gain_from_noc_false_accepts": noc - ref,
                               "loss_from_correct_pair_false_accepts": ver - noc,
                               "corr_fa_only_minus_ref": cfa - ref,
                               "ver_wrong_shipments": armd["verifier"]["wrong"],
                               "ver_spent": armd["verifier"]["spent"], "ref_spent": armd["ref"]["spent"],
                               "ref_correct": ref, "ver_correct": ver}
        return out
    d2 = deltas(p2)

    # random-order robustness for rotation (point estimate averaged over 200 random service orders)
    ro = [flat(deltas(part2(allidx, order_seed=1000 + i))) for i in range(200)]
    ro_mean = {k: float(np.mean([r[k] for r in ro])) for k in ro[0]}

    # bootstrap
    fl1, fl2 = [], []
    for bidx in repo_boot_idx(repo, B_BOOT, SEED):
        fl1.append(flat(part1(bidx)))
        fl2.append(flat(deltas(part2(bidx))))
    ci1 = {k: ci([b[k] for b in fl1]) for k in fl1[0]}
    ci2 = {k: ci([b[k] for b in fl2]) for k in fl2[0]}

    out = {"config": {"K": K, "budgets_per_pair": BUDGETS, "B_boot": B_BOOT, "seed": SEED,
                      "team": "per agent (each agent's ~101 pairs share the budget); results summed over the 4 agents",
                      "order": "logged (agent,task) order; random-order mean over 200 orders reported separately"},
           "part1_point": p1, "part1_ci95": {k: v for k, v in ci1.items()},
           "part2_raw": p2, "part2_deltas_point": d2, "part2_deltas_ci95": ci2,
           "part2_deltas_randomorder_mean": ro_mean}
    json.dump(out, open("/home/claude/rb/out/ws3_samplesize_value/value_results.json", "w"), indent=1)

    for v in VKEYS:
        r = p1[v]
        print(PAPER[v], {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})
    for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
        for key, x in d2[v].items():
            c_ = {kk: ci2[f"{v}/{key}/{kk}"] for kk in ["ref_minus_ver", "gain_from_noc_false_accepts", "loss_from_correct_pair_false_accepts"]}
            print(PAPER[v], key, x, c_)


if __name__ == "__main__":
    main()
