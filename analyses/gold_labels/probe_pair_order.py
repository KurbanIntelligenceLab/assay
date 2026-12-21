import numpy as np, json
from lib import *
import lib
D = load()
# full 408-pair correct matrix
rows = [json.loads(l) for l in open(f"{ROOT}/fi/attempts.jsonl")]
full = {}
for r in rows:
    full.setdefault((r["agent"], r["task"]), np.zeros(N, bool))[r["attempt"]-1] = r["correct"]
fp = list(full)
Cf = np.array([full[p] for p in fp]); tf = np.array([p[1] for p in fp])
kf = am.loao_stratifier_key(Cf, tf)
kmap = {p: kf[i] for i, p in enumerate(fp)}
P = len(D["pairs"])
orders = {
 "file": np.arange(P),
 "agent,int task": np.array(sorted(range(P), key=lambda i:(D["agent"][i], int(D["task"][i])))),
 "agent,str task": np.array(sorted(range(P), key=lambda i:(D["agent"][i], D["task"][i]))),
 "int task,agent": np.array(sorted(range(P), key=lambda i:(int(D["task"][i]), D["agent"][i]))),
}
for name, o in orders.items():
    C = D["C"][o]; A = D["A"][:, o]
    chk = {vk: A[v] for v, vk in enumerate(VKEYS)}
    for kname, key in [("404key", am.loao_stratifier_key(C, D["task"][o])), ("408key", np.array([kmap[D["pairs"][i]] for i in o]))]:
        prof = am.e4b_profile(C, chk, key, 5, K)
        p = prof["v4_judge_same_family"]
        e = am.e4_endpoints(am.e4_cells(C, chk, 5, K, key, "perpair", "same"))
        print(f"{name:16s} {kname} hard {p['strata'][0]['measured']:.3f} easy {p['strata'][-1]['measured']:.3f} slope {p['slope_measured']:.3f} pred {p['slope_predicted']:.3f} diff {e['paired_diff']:.4f}")
