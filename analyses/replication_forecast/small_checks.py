"""Analysis D: small checks on the main FI log (404 pairs, K = 10).

(1) Wrong shipments under stop-and-ship with no budget limit (each pair replayed
    to its first accept within ten logged attempts): how many land on pairs with
    no correct attempt in ten.
(2) The 13 reference-fail tasks alone: alpha-hat, eta-hat and forfeiture for both
    judges (and execution), with a repository bootstrap over the repositories
    those tasks come from. The complementary 89 tasks are reported beside them.
"""
import json

import numpy as np

from common import *

B = 4000
SEED = 20261123

D = load()
An = Analysis(D)
C = D["C"][D["ana"]]
A = An.A
P = C.shape[0]
sv = C.any(1)
res = {"settings": {"bootstrap_B": B, "bootstrap_seed": SEED, "bootstrap_unit": "repository"}}

# ---------------- (1) wrong shipments
hit = A[..., :K].any(-1)                                 # (V,P)
first = A[..., :K].argmax(-1)
shipped_correct = hit & C[np.arange(P)[None, :], first]
wrong = hit & ~shipped_correct                           # (V,P)
picks = An.draws(B, SEED)
ws = {}
for v in range(5):
    tot = int(wrong[v].sum()); noc = int((wrong[v] & ~sv).sum())
    bt_tot, bt_noc, bt_share = [], [], []
    for pick in picks:
        idx = np.concatenate([An.members[An.reps[k]] for k in pick])
        t_ = wrong[v, idx].sum(); n_ = (wrong[v, idx] & ~sv[idx]).sum()
        bt_tot.append(t_); bt_noc.append(n_); bt_share.append(n_ / t_ if t_ else np.nan)
    ws[VN[v]] = {"shipments": int(hit[v].sum()), "correct_shipments": int(shipped_correct[v].sum()),
                 "wrong_shipments": tot, "wrong_on_pairs_with_no_correct_attempt": noc,
                 "wrong_on_pairs_with_a_correct_attempt": tot - noc,
                 "share_on_no_correct_pairs": noc / tot,
                 "wrong_ci": q(bt_tot), "wrong_on_no_correct_ci": q(bt_noc),
                 "share_on_no_correct_pairs_ci": q(bt_share)}
res["wrong_shipments_K10"] = ws
res["n_pairs_no_correct"] = int((~sv).sum())
print(json.dumps(r4(ws), indent=1))
# cross-check with ws3 value_results.json
try:
    w3 = json.load(open(f"{AAMAS}/rebuttal_2026-11/analyses/ws3_samplesize_value/value_results.json"))["part1_point"]
    res["crosscheck_ws3"] = {VN[v]: {"ws3_total": w3[vk]["wrong_shipments_total"],
                                     "ws3_on_no_correct": w3[vk]["wrong_shipments_on_no_correct_pairs"],
                                     "match": (w3[vk]["wrong_shipments_total"] == ws[VN[v]]["wrong_shipments"]
                                               and w3[vk]["wrong_shipments_on_no_correct_pairs"]
                                               == ws[VN[v]]["wrong_on_pairs_with_no_correct_attempt"])}
                             for v, vk in enumerate(VKEYS)}
    print("ws3 cross-check", res["crosscheck_ws3"])
except Exception as e:  # noqa: BLE001
    res["crosscheck_ws3"] = f"failed: {e}"

# ---------------- (2) reference-fail tasks
rf = np.array([t in REF_FAIL for t in An.task])


def subset_stats(mask, label):
    c = C[mask]; a = A[:, mask]
    nr = replay(a); nf = replay(a & c[None])
    Eq = ETAB[a.sum(-1)]; Er = ETAB[(a & c[None]).sum(-1)]
    reps = sorted(set(An.repo[mask]))
    mem = {r: np.flatnonzero(An.repo[mask] == r) for r in reps}
    rng = np.random.default_rng(SEED)
    bal, bet, bfo = [], [], []
    for _ in range(B):
        pick = rng.integers(0, len(reps), len(reps))
        idx = np.concatenate([mem[reps[k]] for k in pick])
        cc = c[idx]; aa = a[:, idx]
        bal.append((aa & ~cc[None]).sum((1, 2)) / (~cc).sum())
        bet.append((aa & cc[None]).sum((1, 2)) / cc.sum() if cc.sum() else np.full(5, np.nan))
        bfo.append(1 - nr[:, idx].sum(1) / nf[:, idx].sum(1))
    bal, bet, bfo = map(np.array, (bal, bet, bfo))
    out = {"n_pairs": int(mask.sum()), "n_tasks": int(len(set(An.task[mask]))),
           "n_repositories": len(reps), "n_figure_tasks": int(len(set(An.task[mask & D["fig"][D["ana"]]]))),
           "correct_attempts": int(c.sum()), "correct_share": float(c.mean()),
           "pairs_with_no_correct": int((~c.any(1)).sum())}
    for v in (IV3, IV4, IV1):
        out[VN[v]] = {"alpha": (a[v] & ~c).sum() / (~c).sum(), "alpha_ci": q(bal[:, v]),
                      "eta": (a[v] & c).sum() / c.sum() if c.sum() else float("nan"),
                      "eta_ci": q(bet[:, v]),
                      "forfeiture": 1 - nr[v].sum() / nf[v].sum(), "forfeiture_ci": q(bfo[:, v]),
                      "forfeiture_pred": 1 - Eq[v].sum() / Er[v].sum()}
    print(label, json.dumps(r4(out)))
    return out


res["reference_fail_13_tasks"] = subset_stats(rf, "13 ref-fail")
res["other_89_tasks"] = subset_stats(~rf, "89 others")
res["reference_fail_13_tasks"]["task_ids"] = sorted(REF_FAIL, key=int)
json.dump(r4(res), open(f"{OUT}/small_checks_results.json", "w"), indent=1)
