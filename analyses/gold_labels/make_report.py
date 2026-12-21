"""Combine the step outputs into results.json and print the tables used in summary.md."""
import json

from lib import VNAMES, T1B_NAMES

OUT = "/home/claude/rb/out/ws1_labels/"
san = json.load(open(OUT + "sanity.json"))
noi = json.load(open(OUT + "noise_results.json"))
sub = json.load(open(OUT + "subsets_results.json"))
ana = json.load(open(OUT + "analytic_results.json"))

CONCL = {"C1": "C1_all_margins_pos", "C2": "C2_all_dalpha_pos",
         "C3": "C3_all5_recomputed", "C3_fixed": "C3_all5_fixed",
         "C3_judges": "C3_judges_recomputed",
         "C4": "C4_inside_null_recomputed", "C4_fixed": "C4_inside_null_fixed",
         "C4b": "C4b_solved_pairs_within_0.02_judges_exec"}


def breakpoints(block):
    """First noise level at which the share of seeds holding drops below 0.95 / 0.50."""
    out = {}
    levels = sorted(block, key=float)
    for c, k in CONCL.items():
        first95 = next((l for l in levels if block[l]["share_holds"][k] < 0.95), None)
        first50 = next((l for l in levels if block[l]["share_holds"][k] < 0.50), None)
        out[c] = {"first_level_share_below_0.95": first95, "first_level_share_below_0.50": first50}
    return out


def q(block, lvl, key):
    d = block[lvl]["quantiles"][key]
    return f"{d['median']:.3f} [{d['p2.5']:.3f},{d['p97.5']:.3f}]"


res = {"step1_sanity": san, "step2_3_noise": noi, "step4_subsets": sub, "step5_analytic": ana,
       "breakpoints": {}}
for sname, block in noi["symmetric"].items():
    res["breakpoints"]["symmetric|" + sname] = breakpoints(block)
for pname, block in noi["directional"].items():
    if pname.startswith("pool"):
        continue
    res["breakpoints"]["directional|" + pname] = breakpoints(block)
json.dump(res, open(OUT + "results.json", "w"), indent=1)

J3, J4, X1 = VNAMES[2], VNAMES[3], VNAMES[0]
for kind in ("symmetric", "directional"):
    for sname, block in noi[kind].items():
        if sname.startswith("pool"):
            continue
        print(f"\n=== {kind} | {sname}")
        for l in sorted(block, key=float):
            sh = block[l]["share_holds"]
            print(f" lvl {l:5s} alpha v3 {q(block,l,'alpha|'+J3)} v4 {q(block,l,'alpha|'+J4)} v1 {q(block,l,'alpha|'+X1)}")
            print(f"           margin v3 {q(block,l,'margin|'+J3)} v4 {q(block,l,'margin|'+J4)} v1 {q(block,l,'margin|'+X1)}")
            print(f"           forf v3 {q(block,l,'forf|'+J3)} v4 {q(block,l,'forf|'+J4)} v1 {q(block,l,'forf|'+X1)}")
            print(f"           dalpha " + " ".join(q(block, l, 'dalpha|' + n) for n in T1B_NAMES))
            for n in VNAMES:
                print(f"           {n:22s} hard {q(block,l,'hard_recomputed|'+n)} easy {q(block,l,'easy_recomputed|'+n)} slope {q(block,l,'slope_recomputed|'+n)} "
                      f"| fixed slope {q(block,l,'slope_fixed|'+n)} share C3 rec {sh['C3_recomputed|'+n]:.2f} fixed {sh['C3_fixed|'+n]:.2f}")
            print(f"           order diff {q(block,l,'order_diff_recomputed')} null lo {q(block,l,'order_null_lo_recomputed')} hi {q(block,l,'order_null_hi_recomputed')}")
            print(f"           solved-minus-pred v3 {q(block,l,'forf_solved_minus_pred|'+J3)} v1 {q(block,l,'forf_solved_minus_pred|'+X1)}")
            print("           shares", {c: sh[k] for c, k in CONCL.items()})
print(json.dumps(res["breakpoints"], indent=1))
