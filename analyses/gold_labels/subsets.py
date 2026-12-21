"""Step 4: rerun C1-C4 on clean-gold task subsets, strata recomputed within the
subset, 95% cluster-bootstrap CIs over the subset's repositories."""
import json
import time

import numpy as np

from lib import *
from noise import flat, holds

B = 2000
M_PERM = 1000
SEED = 20261121

D = load()
fig_task = D["fig"]
rf = np.isin(D["task"], list(REF_FAIL))
SUBSETS = {
    "all_102_tasks": np.ones(len(fig_task), bool),
    "non_figure_38_tasks": ~fig_task,
    "no_reference_fail_89_tasks": ~rf,
    "non_figure_and_no_reference_fail": ~fig_task & ~rf,
    "figure_64_tasks_for_contrast": fig_task,
}

QKEYS = None
res = {"settings": {"bootstrap_B": B, "bootstrap_unit": "repository", "seed": SEED,
                    "order_null_perms": M_PERM,
                    "strata": "5 strata re-cut within each subset (and within each bootstrap resample) on the LOAO key"}}
t0 = time.time()
for si, (name, mask) in enumerate(SUBSETS.items()):
    Ds = subset(D, mask)
    des = Design(Ds)
    rng = np.random.default_rng([SEED, si])
    P = int(Ds["ana"].sum())
    m = des.metrics(Ds["C"], perms=make_perms(rng, M_PERM, P))
    # flat() expects a 'fixed' variant; supply the same key so both are present
    m2 = des.metrics(Ds["C"], key_fixed=des.key(Ds["C"]), perms=make_perms(rng, M_PERM, P))
    o = flat(m2)
    boots, bh = [], []
    for sub in boot_datasets(Ds, rng, B):
        d2 = Design(sub)
        mb = d2.metrics(sub["C"])
        mb["strata_fixed"] = mb["strata_recomputed"]
        for kn in ("recomputed", "fixed"):
            mb["strata_" + kn].update(null_lo=np.nan, null_hi=np.nan, order_inside=False)
        ob = flat(mb)
        boots.append(ob)
        bh.append(holds(ob))
    ci = {}
    for k in o:
        if k.startswith(("order_null", "order_inside")) or k.endswith("_fixed") or "_fixed|" in k:
            continue
        x = np.array([b[k] for b in boots], float)
        ci[k] = {"estimate": round(float(o[k]), 4),
                 "ci95": [round(float(np.nanquantile(x, 0.025)), 4), round(float(np.nanquantile(x, 0.975)), 4)]}
    h = holds(o)
    bshare = {k: round(float(np.mean([b[k] for b in bh])), 4) for k in bh[0]
              if not k.startswith("C4_inside") and "_fixed" not in k}
    res[name] = {
        "n_tasks": int(len(set(Ds["task"]))), "n_pairs": P,
        "n_repositories": int(len(set(Ds["repo"]))),
        "estimates_with_ci": ci,
        "order_test": {"mean_diff": round(o["order_diff_recomputed"], 4),
                       "null_95": [round(o["order_null_lo_recomputed"], 4), round(o["order_null_hi_recomputed"], 4)],
                       "inside": bool(o["order_inside_recomputed"])},
        "holds_point_estimate": {k: bool(v) for k, v in h.items() if "_fixed" not in k},
        "share_bootstrap_resamples_holding": bshare,
        "detail": summarise_metrics(m),
    }
    print(f"{name}: tasks {res[name]['n_tasks']} pairs {P} repos {res[name]['n_repositories']} [{time.time()-t0:.0f}s]")
    for v in range(5):
        n = VNAMES[v]
        print(f"   {n:24s} eta {o['eta|'+n]:.3f} alpha {o['alpha|'+n]:.3f} {ci['alpha|'+n]['ci95']} forf {o['forf|'+n]:.3f} {ci['forf|'+n]['ci95']} "
              f"hard {o['hard_recomputed|'+n]:.3f} easy {o['easy_recomputed|'+n]:.3f} slope {o['slope_recomputed|'+n]:.3f} {ci['slope_recomputed|'+n]['ci95']}")
    print("   dalpha", [round(o['dalpha|'+n], 3) for n in T1B_NAMES], [ci['dalpha|'+n]['ci95'] for n in T1B_NAMES])
    print("   order", res[name]["order_test"], "holds", {k: v for k, v in h.items() if k.startswith(("C1_all", "C2_all", "C3_all5_rec", "C4_inside_null_rec"))})
json.dump(res, open("/home/claude/rb/out/ws1_labels/subsets_results.json", "w"), indent=1)
