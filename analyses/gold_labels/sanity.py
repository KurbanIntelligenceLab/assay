"""Step 1: reproduce the CONTEXT.md sanity numbers on the FI log, and check the
batched implementation in lib.py against the authors' assay_metrics."""
import json
import numpy as np
from lib import *

D = load()
des = Design(D)
Cf = D["C"]
C = Cf[D["ana"]]
A = des.A
ag = D["agent"][D["ana"]]
print("pairs", C.shape, "correct share", round(C.mean(), 3),
      {a: round(C[ag == a].mean(), 3) for a in ["a1", "a2", "a3", "a4"]})
m = des.metrics(Cf, perms=make_perms(np.random.default_rng(0), 1000, C.shape[0]))
for v in range(5):
    print(f"{VNAMES[v]:24s} eta {m['eta'][v]:.3f} alpha {m['alpha'][v]:.3f} forf {m['forf'][v]:.3f} "
          f"solved-forf {m['forf_solved'][v]:.3f} pred {m['pred_solved'][v]:.3f}")
print("n pairs with >=1 correct", m["n_solved_pairs"])
st = m["strata_recomputed"]
print("stratum solve rate", st["p"].round(3))
for v in range(5):
    print(f"{VNAMES[v]:24s} hard {st['hard'][v]:.3f} easy {st['easy'][v]:.3f} "
          f"slope {st['slope_meas'][v]:.3f} pred {st['slope_pred'][v]:.3f}")
print("order diff", round(st["order_diff"], 4), "batched null(1000)", round(st["null_lo"], 4), round(st["null_hi"], 4))
print("Table1B delta alpha", dict(zip(T1B_NAMES, m["dalpha"].round(3))))

# ---- cross-check against the authors' library (bit-exact expected)
key_lib = am.loao_stratifier_key(Cf, D["task"])[D["ana"]]
assert np.array_equal(key_lib, des.key(Cf)), "key mismatch"
chk = {vk: A[v] for v, vk in enumerate(VKEYS)}
e = am.e4_endpoints(am.e4_cells(C, chk, 5, K, key_lib, "perpair", "same"))
nul = am.e4_null_permutation(C, chk, 5, K, key_lib, n_sim=1000, seed=0, split="same")
prof = am.e4b_profile(C, chk, key_lib, 5, K)
print("lib order diff", round(e["paired_diff"], 4), "lib perm null CI (1000)", np.round(nul["paired_diff_null_ci"], 4))
for v, vk in enumerate(VKEYS):
    p = prof[vk]
    assert abs(p["strata"][0]["measured"] - st["hard"][v]) < 1e-12
    assert abs(p["slope_measured"] - st["slope_meas"][v]) < 1e-12
    assert abs(p["slope_predicted"] - st["slope_pred"][v]) < 1e-12
assert abs(e["paired_diff"] - st["order_diff"]) < 1e-12
for v, vk in enumerate(VKEYS):
    r = am.estimate_verifier_rates(C.ravel(), A[v].ravel())
    assert abs(r["eta"] - m["eta"][v]) < 1e-12 and abs(r["alpha"] - m["alpha"][v]) < 1e-12
print("batched == library: OK")

# ---- forfeiture CIs, cluster bootstrap over 30 repositories
rng = np.random.default_rng(20261120)
B = 2000
bf, bfs = [], []
for sub in boot_datasets(D, rng, B):
    c = sub["C"][sub["ana"]]; a = sub["A"][:, sub["ana"]]
    nr = replay(a); nf = replay(a & c[None])
    bf.append(1 - nr.sum(1) / nf.sum(1))
    sv = c.any(1)
    bfs.append(1 - nr[:, sv].sum(1) / nf[:, sv].sum(1))
lo, hi = np.quantile(np.array(bf), [0.025, 0.975], axis=0)
for v in range(5):
    print(f"forfeiture {VNAMES[v]:24s} {m['forf'][v]:.3f} [{lo[v]:.3f}, {hi[v]:.3f}]")

res = {"sanity": summarise_metrics(m),
       "forfeiture_ci95_cluster_bootstrap": {VNAMES[v]: [round(lo[v], 4), round(hi[v], 4)] for v in range(5)},
       "library_perm_null_ci_1000": [round(x, 4) for x in nul["paired_diff_null_ci"]],
       "bootstrap": {"B": B, "seed": 20261120, "unit": "repository (30)"},
       "correct_share_by_agent": {a: round(float(C[ag == a].mean()), 4) for a in ["a1", "a2", "a3", "a4"]}}
json.dump(res, open("/home/claude/rb/out/ws1_labels/sanity.json", "w"), indent=1)
