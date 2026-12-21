"""Mechanism of false acceptance and of premature stopping, main log (FI), free.
Counted false accepts = judge-accepted attempts that gold marks wrong, on the 404 analysis pairs."""
import sys, json, collections
import numpy as np
sys.path.insert(0, "<repo_root>/analyses/common")
import assaylib as L

rows = [json.loads(l) for l in open(f"{L.ROOT}/results_e11FI/attempts.jsonl")]
rows = [r for r in rows if (r["agent"], r["task"]) not in L.DROP]
out = {}
for jk, jn in (("v4_judge_same_family", "same"), ("v5_judge_cross_family", "cross")):
    acc = [r for r in rows if r["verifiers"][jk] is True]
    rej = [r for r in rows if r["verifiers"][jk] is False]
    fa = [r for r in acc if not r["correct"]]
    tr = [r for r in rej if not r["correct"]]
    def prof(S):
        n = len(S)
        c = collections.Counter()
        for r in S:
            ran = (r["exit_code"] == 0) and not r["timed_out"]
            wrote = bool(r["wrote_declared_output"])
            c["ran_ok"] += ran
            c["wrote"] += wrote
            c["ran_and_wrote"] += ran and wrote
            c["fig"] += r["figure_task"]
            c["fm_" + str(r["failure_mode"])] += 1
        return {"n": n, **{k: round(v / n, 3) for k, v in c.items()}}
    out[jn] = {"false_accepts": prof(fa), "rejected_wrong": prof(tr)}
    # judge's accept rate among wrong attempts, by whether the run completed & wrote output
    W = [r for r in rows if not r["correct"] and r["verifiers"][jk] is not None]
    good = [r for r in W if r["exit_code"] == 0 and not r["timed_out"] and r["wrote_declared_output"]]
    bad = [r for r in W if not (r["exit_code"] == 0 and not r["timed_out"] and r["wrote_declared_output"])]
    out[jn]["alpha_complete_wrong"] = round(np.mean([r["verifiers"][jk] for r in good]), 3)
    out[jn]["alpha_incomplete_wrong"] = round(np.mean([r["verifiers"][jk] for r in bad]), 3)
    out[jn]["n_complete_wrong"] = len(good); out[jn]["n_incomplete_wrong"] = len(bad)
    Cc = [r for r in rows if r["correct"] and r["verifiers"][jk] is not None]
    out[jn]["eta"] = round(np.mean([r["verifiers"][jk] for r in Cc]), 3)

# premature stopping: pairs where the judge closes on a wrong attempt before the first correct one
D = L.load(); Dg = L.Design(D)
C = D["C"][D["ana"]]; A = D["A"][:, D["ana"]]
key = Dg.key(D["C"]); order = np.argsort(key, kind="stable"); sts = np.array_split(order, 5)
for v, jn in ((2, "same"), (3, "cross")):
    a = A[v]
    first_acc = np.where(a.any(1), a.argmax(1), 99)
    ac = a & C
    first_ref = np.where(ac.any(1), ac.argmax(1), 99)
    closes_wrong = (first_acc < 99) & ~C[np.arange(len(C)), np.minimum(first_acc, 9)]
    lost = closes_wrong & (first_ref < 99)        # a correct+accepted attempt existed later
    res = {"pairs": int(len(C)), "closed_by_false_accept": int(closes_wrong.sum()),
           "of_which_a_later_attempt_was_correct_and_accepted": int(lost.sum()),
           "mean_attempts_left_when_closed_wrong": round(float((9 - first_acc[closes_wrong]).mean()), 2),
           "by_stratum_hard_to_easy": []}
    for st in sts:
        cw = closes_wrong[st]; cl = (first_acc[st] < 99)
        res["by_stratum_hard_to_easy"].append({
            "solve_rate": round(float(C[st].mean()), 3),
            "share_of_closes_that_are_false": round(float(cw.sum() / max(cl.sum(), 1)), 3),
            "mean_close_attempt": round(float((first_acc[st][cl] + 1).mean()), 2),
            "pairs_closed_wrong_with_later_correct": int(lost[st].sum())})
    out[jn]["premature"] = res
json.dump(out, open("mech_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
