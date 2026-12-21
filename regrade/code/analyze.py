"""E-A analysis: how much do the paper's numbers depend on GPT-4o's figure labels?

Labels compared (figure tasks only; the 38 executable-gold tasks are never changed):
  gpt4o      - the benchmark's labels used in the paper (mean of 3 GPT-4o samples >= 60)
  gemini / qwen / luna - the benchmark's own prompt, 3 samples each, same pass mark, by graders of
               three other families (Google, Alibaba, OpenAI's current generation)
  consensus  - majority of the three new graders (independent of GPT-4o)
  bound_hi / bound_lo - every attempt where consensus and GPT-4o disagree set to correct / to wrong
Attempts whose figure was not archived (files over the 4 MB artifact cap) keep the GPT-4o label;
attempts that wrote no figure are wrong under every grader (the benchmark scores them 0).

Outputs agreement (raw %, Cohen's kappa) overall and within the judge-accepted gold-wrong attempts
(the ones that define alpha), GPT-4o's own test-retest flip rate, and every headline number under
each label set with 95% repository-cluster bootstrap CIs.
Usage: python3 -P analyze.py [--boot 500] [--perm 300]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from assaylib import (Design, VNAMES, boot_datasets, load, make_perms,  # noqa: E402
                      summarise_metrics)

GRADERS = {"gemini": "google__gemini-3.8-flash.jsonl", "qwen": "qwen__qwen3.8-flash.jsonl",
           "luna": "openai__gpt-5.6-luna.jsonl"}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--perm", type=int, default=300)
    a = ap.parse_args()
    D = load()
    pos = {p: i for i, p in enumerate(D["pairs"])}
    raw = {}
    for line in open(os.path.join(os.path.dirname(HERE), "..", "..", "results_e11FI", "attempts.jsonl")):
        r = json.loads(line)
        raw[f"{r['agent']}|{r['task']}|{r['attempt']}"] = r
    lab = {}
    for g, f in GRADERS.items():
        lab[g] = {}
        for line in open(os.path.join(HERE, "out", f)):
            d = json.loads(line)
            lab[g][d["key"]] = d
    figkeys = [k for k, r in raw.items() if r["figure_task"]]
    regraded = [k for k in figkeys if all(k in lab[g] and not lab[g][k]["nofig"] for g in GRADERS)]
    missing = [k for k in figkeys if raw[k]["wrote_declared_output"] and k not in regraded]
    print(f"figure attempts {len(figkeys)}, regraded by all three {len(regraded)}, "
          f"wrote output but not regradable {len(missing)}")
    R = {"n_figure_attempts": len(figkeys), "n_regraded": len(regraded), "n_not_regradable": len(missing)}

    g4 = np.array([raw[k]["correct"] for k in regraded])
    L = {g: np.array([lab[g][k]["correct"] for k in regraded]) for g in GRADERS}
    votes = sum(L[g].astype(int) for g in GRADERS)
    L["consensus"] = votes >= 2
    # Calibration-matched variant: each grader's pass mark moved so that it calls the same share of
    # regraded attempts correct as GPT-4o does (removes a pure severity difference between graders).
    # For task 63 (two figures) the per-attempt score is the minimum of the figure means.
    S = {g: np.array([min(lab[g][k]["scores"]) for k in regraded]) for g in GRADERS}
    target = g4.mean()
    cal = {}
    for g in GRADERS:
        cands = np.unique(S[g])
        thr = min(cands, key=lambda t: abs((S[g] >= t).mean() - target))
        cal[g] = float(thr)
        L[g + "_cal"] = S[g] >= thr
    L["consensus_cal"] = sum(L[g + "_cal"].astype(int) for g in GRADERS) >= 2
    from scipy.stats import spearmanr
    s4 = np.array([raw[k]["primary_grader_scores"][0] if len(raw[k]["primary_grader_scores"]) == 1
                   else min(raw[k]["primary_grader_scores"]) for k in regraded])
    R_cal = {"matched_pass_marks": cal,
             "spearman_with_gpt4o": {g: float(spearmanr(S[g], s4)[0]) for g in GRADERS},
             "spearman_between": {f"{a}~{b}": float(spearmanr(S[a], S[b])[0]) for a, b in
                                  (("gemini", "qwen"), ("gemini", "luna"), ("qwen", "luna"))}}
    # judge-accepted gold-wrong attempts (define alpha): accepted by same- or cross-family judge
    accw = np.array([bool((not raw[k]["correct"]) and (raw[k]["verifiers"]["v4_judge_same_family"] or
                                                        raw[k]["verifiers"]["v5_judge_cross_family"])) for k in regraded], bool)
    agr = {}
    for g in list(GRADERS) + ["consensus"] + [g + "_cal" for g in GRADERS] + ["consensus_cal"]:
        agr[g] = {"agree_with_gpt4o": float((L[g] == g4).mean()), "kappa_with_gpt4o": kappa(L[g], g4),
                  "share_correct": float(L[g].mean()),
                  "gpt4o_wrong_called_correct": float(L[g][~g4].mean()),
                  "gpt4o_correct_called_wrong": float((~L[g])[g4].mean()),
                  "judge_accepted_gpt4o_wrong_called_correct": float(L[g][accw].mean()),
                  "n_judge_accepted_gpt4o_wrong": int(accw.sum())}
    pair = {}
    gs = list(GRADERS)
    for i in range(3):
        for j in range(i + 1, 3):
            pair[f"{gs[i]}~{gs[j]}"] = {"agree": float((L[gs[i]] == L[gs[j]]).mean()),
                                        "kappa": kappa(L[gs[i]], L[gs[j]])}
    R["agreement"] = agr
    R["calibration"] = R_cal
    R["grader_pairs"] = pair
    R["gpt4o_share_correct"] = float(g4.mean())
    # borderline: GPT-4o mean score within 10 of the pass mark
    sc = np.array([raw[k]["primary_grader_scores"][0] for k in regraded])
    border = np.abs(sc - 60) < 10
    R["disagreement_in_gpt4o_borderline_50_70"] = float((L["consensus"] != g4)[border].mean())
    R["disagreement_outside_borderline"] = float((L["consensus"] != g4)[~border].mean())
    R["share_of_disagreements_in_borderline"] = float(border[L["consensus"] != g4].mean())
    # GPT-4o test-retest
    rt = os.path.join(HERE, "out", "openai__gpt-4o-2024-05-13__retest.jsonl")
    if os.path.exists(rt):
        rr = [json.loads(l) for l in open(rt)]
        rr = [d for d in rr if not d["nofig"]]
        flips = [d["correct"] != raw[d["key"]]["correct"] for d in rr]
        R["gpt4o_retest"] = {"n": len(rr), "label_flip_rate": float(np.mean(flips)),
                             "mean_abs_score_change": float(np.mean([abs(d["scores"][0] - d["gpt4o_score"]) for d in rr]))}
    # label sets -> gold matrices
    sets = {"gpt4o": D["C"].copy()}
    for name in list(GRADERS) + ["consensus", "consensus_cal", "bound_hi", "bound_lo"]:
        C = D["C"].copy()
        for idx, k in enumerate(regraded):
            ag, t, at = k.split("|")
            i, j = pos[(ag, t)], int(at) - 1
            if name in L:
                C[i, j] = L[name][idx]
            elif name == "bound_hi":
                C[i, j] = g4[idx] or L["consensus"][idx]
            else:
                C[i, j] = g4[idx] and L["consensus"][idx]
        sets[name] = C
    rng = np.random.default_rng(11)
    perms = make_perms(rng, a.perm, int(D["ana"].sum()))
    des = Design(D)
    out = {}
    for name, C in sets.items():
        m = des.metrics(C, perms=perms)
        s = summarise_metrics(m)
        # bootstrap CIs: forfeiture (3 headline verifiers), hardest-minus-easiest, slope (judges)
        rngb = np.random.default_rng(7)
        bf, bh, bs, ba = [], [], [], []
        Dn = dict(D)
        Dn["C"] = C
        for sub in boot_datasets(Dn, rngb, a.boot):
            d2 = Design(sub)
            mm = d2.metrics(sub["C"])
            st = mm["strata_recomputed"]
            bf.append(mm["forf"])
            bh.append(st["hard"] - st["easy"])
            bs.append(st["slope_meas"])
            ba.append(mm["alpha"])
        q = lambda x: np.round(np.quantile(np.array(x), [0.025, 0.975], axis=0), 3).T.tolist()
        s["ci_forfeiture"] = dict(zip(VNAMES, q(bf)))
        s["ci_hard_minus_easy"] = dict(zip(VNAMES, q(bh)))
        s["ci_slope"] = dict(zip(VNAMES, q(bs)))
        s["ci_alpha"] = dict(zip(VNAMES, q(ba)))
        s["n_attempts_changed_vs_gpt4o"] = int((C != D["C"]).sum())
        out[name] = s
        st = s["strata_recomputed"]
        print(f"{name:10s} changed {s['n_attempts_changed_vs_gpt4o']:4d} | alpha same/cross "
              f"{s['alpha']['v3 same-family judge']:.3f}/{s['alpha']['v4 cross-family judge']:.3f} | forf same/cross/exec "
              f"{s['forfeiture_K10']['v3 same-family judge']:.3f}/{s['forfeiture_K10']['v4 cross-family judge']:.3f}/"
              f"{s['forfeiture_K10']['v1 execution']:.3f} | same strata {st['measured_by_stratum']['v3 same-family judge']} "
              f"| order {st['order_test_mean_diff']:+.4f} {st.get('order_null_95')}")
    R["label_sets"] = out
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "label_sets"}, indent=1))


if __name__ == "__main__":
    main()
