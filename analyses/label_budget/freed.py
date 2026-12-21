"""(B, part 3) Where do attempts freed by false accepts on no-correct pairs go under Rotation, and what do they buy?
Compares the realised gain (Y_noc - Y_ref) with the Lemma 3.1 prediction sum_t extra_t * r_t, where extra_t is
the additional attempts pair t receives in the 'noc' arm relative to the reference and r_t = (accept & correct)
rate of pair t over its 10 logged attempts (= p_t * eta_t).
Repository bootstrap, B_BOOT resamples, seed SEED."""
import json, numpy as np
from common import *
from value import first_accept, rotation_alloc, arms, K

B_BOOT = 2000
SEED = 12
D = load("fi")
C, A, agent, repo = D["C"], D["A"], D["agent"], D["repo"]


def alloc_and_yield(Cm, acc, Bp):
    T = len(Cm)
    hit, n = first_accept(acc)
    al = rotation_alloc(n, Bp * T, np.arange(T))
    corr_first = hit & Cm[np.arange(T), np.where(hit, n - 1, 0)]
    shipped = hit & (al >= n)
    return al, int((shipped & corr_first).sum())


def run(idx):
    out = {}
    for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
        for Bp in [2, 3, 5]:
            freed = gain = pred = 0.0
            for a in AGENTS:
                s = idx[agent[idx] == a]
                Cm, Am = C[s], A[v][s]
                ar = arms(Cm, Am)
                N = ~Cm.any(1)
                al_r, y_r = alloc_and_yield(Cm, ar["ref"], Bp)
                al_n, y_n = alloc_and_yield(Cm, ar["noc_fa_only"], Bp)
                r_t = (Am & Cm).mean(1)
                freed += (al_r[N] - al_n[N]).sum()
                extra = np.clip(al_n - al_r, 0, None) * (~N)
                pred += (extra * r_t).sum()
                gain += y_n - y_r
            out[f"{v}|B{Bp}"] = {"freed_attempts": float(freed), "realised_gain": float(gain),
                                 "lemma_pred_gain": float(pred),
                                 "gain_per_freed_attempt": float(gain / freed) if freed else float("nan")}
    return out


pt = run(np.arange(len(C)))
boots = [run(b) for b in repo_boot_idx(repo, B_BOOT, SEED)]
res = {"config": {"B_boot": B_BOOT, "seed": SEED, "policy": "Rotation, logged order, per-agent team"}, "point": pt,
       "ci95": {k: {kk: ci([b[k][kk] for b in boots]) for kk in pt[k]} for k in pt}}
json.dump(res, open("/home/claude/rb/out/ws3_samplesize_value/freed_results.json", "w"), indent=1)
for k in pt:
    print(k, {kk: round(x, 3) for kk, x in pt[k].items()}, {kk: [round(y, 3) for y in res['ci95'][k][kk]] for kk in pt[k]})
