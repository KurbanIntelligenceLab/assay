# The numbers the draft's experiments section states, rebuilt from the result
# files with the rounding the draft uses. collect() returns (label, string)
# pairs; check() tests that each string is in the .tex (whitespace-insensitive)
# and returns the misses. refill(old, new) rewrites strings that changed.
import json, re

import os
A = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
TEX = A + "assay_main.tex"


def f(x, d=2, sign=False):
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(lo, hi, d=2):
    return f"[${f(lo, d)}$, ${f(hi, d)}$]"


def cii(lo, hi, d=2):
    return f"[{f(lo, d)},{f(hi, d)}]"


def collect(fi_dir, f_dir, res_dir=A + "results", strict=True):
    """(label, string) pairs the draft must contain; asserts the facts the
    prose states in words (every margin excludes zero, all checks regressive...)."""
    J = lambda p: json.load(open(p))
    FI = lambda s: J(f"{fi_dir}/{s}.json")
    F = lambda s: J(f"{f_dir}/{s}.json")
    out = []
    need = lambda label, s: out.append((label, s))

    def ok(cond, msg):
        if strict:
            assert cond, msg

    # E1 (judge-independent)
    rows = [json.loads(l) for l in open(A + "results/attempts.jsonl")]
    ok(len(rows) == 4080, "attempts")
    need("E1 attempts", "$4{,}080$ attempts")
    tok = sum(float(r["cost"]["solver_tokens"]) for r in rows) / 1e6
    need("E1 solver tokens", f"${tok:.1f}$M solver tokens")
    need("E1 dollars", f"\\${sum(float(r['usd']) for r in rows):.2f} in all")
    m = J(A + "results/e1_manifest.json")
    ok(m["n_tasks"] == 102, "tasks")
    need("E1 temperature", f"temperature ${ {a['temperature'] for a in m['agents']}.pop() }$")

    # E2
    e2 = FI("e2")
    names = {"v1_executes": "executes            ", "v2_schema": "output schema valid ",
             "v4_judge_same_family": "same-family judge   ", "v5_judge_cross_family": "cross-family judge  ",
             "v6_schema_or_cross": "$v_2\\vee v_5$       "}
    for v, nm in names.items():
        x = e2[v]
        cost = "$0$" if x["check_tokens_per_attempt"] == 0 else "$" + f"{round(x['check_tokens_per_attempt']):,}".replace(",", "{,}") + "$"
        need(f"E2 row {v}", f"& {nm}& ${f(x['eta'])}$ & ${f(x['alpha'])}$ & ${f(x['margin'])}$ {ci(*x['margin_ci'])} & {cost} \\\\")
        ok(not (x["margin_ci"][0] <= 0 <= x["margin_ci"][1]), "margin excludes zero")
    need("E2 judge eta", f"accept ${f(e2['v4_judge_same_family']['eta'])}$ of correct")
    ok(f(e2['v4_judge_same_family']['eta']) == f(e2['v5_judge_cross_family']['eta']), "judge etas equal at 2dp")
    need("E2 judge alphas", f"${f(e2['v4_judge_same_family']['alpha'])}$ ($v_4$) and ${f(e2['v5_judge_cross_family']['alpha'])}$ ($v_5$)")
    fa = [e2['v1_executes']['alpha'], e2['v2_schema']['alpha']]
    need("E2 free alphas", f"${f(min(fa))}$--${f(max(fa))}$")
    ok(all(round(e2[v]["check_usd_per_attempt"], 3) == 0.005 for v in ("v4_judge_same_family", "v5_judge_cross_family")), "usd/call")
    ok(all(3150 <= e2[v]["check_tokens_per_attempt"] <= 3250 for v in ("v4_judge_same_family", "v5_judge_cross_family")), "tokens/call")
    e11 = J(A + "results/e11.json")
    sc = e11["scaffold_within_judge_model"]["FI"]
    wa = [sc[j][fam]["wrong_alpha"] for j in sc for fam in sc[j]]
    ce = [sc[j][fam]["correct_eta"] for j in sc for fam in sc[j]]
    need("E2 scaffold range", f"by ${f(min(x['self_debug_minus_direct'] for x in wa))}$ to ${f(max(x['self_debug_minus_direct'] for x in wa))}$")
    ok(all(x["ci"][0] > 0 for x in wa), "scaffold intervals above zero")
    need("E2 scaffold eta", f"by at most ${f(max(abs(x['self_debug_minus_direct']) for x in ce))}$")
    tr = [t for v in ("v4_judge_same_family", "v5_judge_cross_family") for t in e2[v]["transfer_by_domain"].values()]
    nok = sum(t["eta_transfers"] for t in tr) + sum(t["alpha_transfers"] for t in tr)
    need("E2 transfer count", f"${nok}$ of $16$")
    miss = []
    for t in tr:
        for k in ("eta", "alpha"):
            if not t[f"{k}_transfers"]:
                lo, hi = t[f"{k}_heldout_ci"]; o = t[f"{k}_from_others"]
                miss.append(lo - o if o < lo else o - hi)
    ok(len(miss) == 16 - nok and max(miss) <= 0.05, "transfer misses")
    ok(all(t["eta_transfers"] and t["alpha_transfers"] for v in ("v1_executes", "v2_schema", "v6_schema_or_cross")
           for t in e2[v]["transfer_by_domain"].values()), "free checks transfer")

    # E4 table
    e4, t4 = FI("e4"), FI("e4table")
    ok(t4["check_rows_average_to_pooled"] and t4["pooled_matches_e4_json"] and t4["cap_3_matches_e5_json"], "e4table flags")

    def cells(r):
        return (f"${f(r['paired_diff'], 3, True)}$ & {ci(*r['paired_diff_ci'], 3)} & {ci(*r['null_ci'], 3)} & "
                f"${f(r['ols_slope'])}$ & {ci(*r['ols_slope_null_ci'])} \\\\")
    for lab, r in [(r"\textbf{Pooled (primary)} & ", t4["pooled"]),
                   (r"$v_1$ executes            & ", t4["per_check"]["v1_executes"]),
                   (r"$v_2$ schema valid        & ", t4["per_check"]["v2_schema"]),
                   (r"$v_4$ same-family judge   & ", t4["per_check"]["v4_judge_same_family"]),
                   (r"$v_5$ cross-family judge  & ", t4["per_check"]["v5_judge_cross_family"]),
                   (r"$v_6$ $v_2\vee v_5$       & ", t4["per_check"]["v6_schema_or_cross"]),
                   (r"Same-attempt stratifier   & ", t4["same_attempt_stratifier"]),
                   (r"Persistence limit $K{=}3$ & ", t4["cap_3"])]:
        need("E4 row " + lab.strip(" &"), lab + cells(r))
        ok(r["consistent_with_null"] and r["slope_consistent_with_null"], f"E4 row outside null: {lab}")
    lo_ = [r["paired_diff"] for r in t4["leave_one_check_out"].values()]
    ok(all(r["consistent_with_null"] for r in t4["leave_one_check_out"].values()), "LOCO")
    need("E4 LOCO range", f"inside its null (${f(min(lo_), 3, True)}$ to ${f(max(lo_), 3, True)}$)")
    ok(all(x["consistent_with_null"] for x in e4["leave_one_agent_out"].values()), "LOAO")
    need("E4 cells/pairs", f"(${e4['n_cells']}$ cells, ${e4['pair_set']['n_pairs_analysed']}$ pairs)")
    need("E4 MDE", f"power: ${f(e4['null']['mde_paired_diff_80pct'], 3)}$.")
    ok(e4["null_mode"] == "within_pair_permutation" and e4["consistent_with_null"], "E4 verdict")

    # E3 (text mentions; the table rows are checked cell by cell in check())
    e3 = FI("e3")["v4_judge_same_family"]["3"]
    e3v5 = FI("e3")["v5_judge_cross_family"]["3"]["INDEX_r"]
    need("E3 cross-family", f"gains ${e3v5['delta_yield']:+d}$ (${cii(*[round(c) for c in e3v5['delta_yield_ci']], 0)}$)".replace(".", ""))
    usd = FI("e3")["usd_budget"]
    need("E3 dollars", f"it gains ${usd['v4_judge_same_family']['3']['INDEX_r']['delta_yield']:+d}$ and ${usd['v5_judge_cross_family']['3']['INDEX_r']['delta_yield']:+d}$")
    need("E3 dollars adaptive", f"policy loses ${-usd['v4_judge_same_family']['3']['ADAPTIVE']['delta_yield']}$ and ${-usd['v5_judge_cross_family']['3']['ADAPTIVE']['delta_yield']}$")
    need("E3 text", f"ships ${e3['INDEX_r']['yield']}$ correct artifacts against ${e3['UNIFORM']['yield']}$")
    need("E3 text oracle", f"at ${e3['ORACLE_r']['yield']}$, while")
    need("E3 text adaptive", f"policy ships ${e3['ADAPTIVE']['yield']}$ (Table")
    ok(e3["INDEX_q"]["yield"] == e3["INDEX_r"]["yield"], "index q = r")

    # E4b / E4c
    b = FI("e4b")
    v4, v5, v1 = b["v4_judge_same_family"], b["v5_judge_cross_family"], b["v1_executes"]
    need("E4b v4", f"slope is ${f(v4['slope_measured'])}$ (${cii(*v4['slope_measured_ci'])}$) for the same-family judge against ${f(v4['slope_predicted'])}$")
    need("E4b v5", f"${f(v5['slope_measured'])}$ against ${f(v5['slope_predicted'])}$ for the cross-family")
    need("E4b v1", f"${f(v1['slope_measured'])}$ against ${f(v1['slope_predicted'])}$ for $v_1$")
    ok(all(b[v]["regressive_measured"] for v in b if v.startswith("v")), "E4b regressive")
    need("E4b strata", f"${f(v4['strata'][0]['measured'])}$ of its attempts and the easiest ${f(v4['strata'][-1]['measured'])}$")
    c = FI("e4c")["v4_judge_same_family"]
    need("E4c raw", f"from ${f(c['strata'][0]['ratio'])}$ to ${f(c['strata'][-1]['ratio'])}$")
    need("E4c null raw", f"(${f(c['ratio_null_mean'][0])}$ to ${f(c['ratio_null_mean'][-1])}$)")
    need("E4c ratios", ", ".join(f"${f(s['ratio_vs_orderfree'])}$" for s in c["strata"][:4]) + f" and ${f(c['strata'][4]['ratio_vs_orderfree'])}$, the")
    need("E4c slope", f"slope (${f(c['slope'])}$) lies inside its order-free interval (${cii(*c['slope_null_ci'])}$)")
    need("E4c yield", f"the rate, ${f(c['yield_rate'], 3)}$, lies inside its permutation interval ${cii(*c['yield_rate_null_ci'], 3)}$ ($p={f(c['yield_rate_p'])}$)")
    ok(all(x["flat"] and x["yield_consistent"] for k, x in FI("e4c").items() if k.startswith("v")), "E4c all checks")

    # E5
    e5 = FI("e5"); cs = e5["cap_sweep"]
    need("E5 sweep", f"${f(cs['3']['paired_diff'], 3, True)}$, ${f(cs['5']['paired_diff'], 3, True)}$ and ${f(cs['10']['paired_diff'], 3, True)}$ at $K=3,5,10$")
    ok(all(cs[k]["consistent"] for k in cs), "cap sweep consistent")
    need("E5 limit", f"off by ${f(cs['3']['paired_diff_if_cap_ignored'])}$, ${f(cs['5']['paired_diff_if_cap_ignored'])}$ and ${f(cs['10']['paired_diff_if_cap_ignored'])}$")
    nc = e5["negative_control"]["v4"][-1]
    ok(nc["threshold"] == 90, "threshold 90")
    need("E5 negctl", f"$\\hat\\alpha$ is ${f(nc['alpha'], 3)}$ and measured withdrawal ${f(nc['withdrawal_measured'], 3)}$ against ${f(nc['withdrawal_predicted'], 3)}$")
    pl = e5["shuffle_placebo"]
    ok(max(abs(x["within_margin_mean"]) for x in pl.values()) < 0.002 and all(x["shuffles"] == 200 for x in pl.values()), "placebo")
    rm = [x["within_task_margin"] for x in e5["real_within_task_margin"].values()]
    need("E5 real margins", f"${f(min(rm))}$ to ${f(max(rm))}$ ($p={f(max(x['permutation_p'] for x in e5['real_within_task_margin'].values()), 3)}$)")

    # E6 under identical input
    e6 = F("e6"); s_, x_, d_ = e6["v4_judge_same_family"], e6["v5_judge_cross_family"], e6["same_minus_cross"]
    need("E6 same", f"at ${f(s_['corr_alpha_vs_hardness'])}$ (${cii(*s_['corr_ci'])}$)")
    need("E6 cross", f"at ${f(x_['corr_alpha_vs_hardness'])}$ (${cii(*x_['corr_ci'])}$)")
    need("E6 diff", f"${f(d_['corr'])}$ (${cii(*d_['corr_ci'])}$)")
    need("E6 precision", f"${f(d_['precision'], 3)}$ (${cii(*d_['precision_ci'], 3)}$)")
    need("E6 mean alpha", f"rates of ${f(s_['mean_alpha'])}$ and ${f(x_['mean_alpha'])}$")
    e2F = F("e2")
    need("E6 sensitivities", f"sensitivities of ${f(e2F['v4_judge_same_family']['eta'])}$ and ${f(e2F['v5_judge_cross_family']['eta'])}$")
    lw = e11["family_own_leniency_F"]["all"]["wrong_alpha"]
    need("E6 leniency", f"(${f(lw['leniency'], 3, True)}$, ${cii(*lw['ci'], 3)}$)")
    nf = F("e6nf"); nm = nf["same_minus_cross"]
    ok(nf["tasks"] == 38, "38 non-figure tasks")
    ok(not (nm["corr_ci"][0] > 0 or nm["corr_ci"][1] < 0) and not (nm["precision_ci"][0] > 0 or nm["precision_ci"][1] < 0), "non-figure family difference null")
    lnf = e11["family_own_leniency_F"]["nonfigure"]["wrong_alpha"]
    need("E6 non-figure", f"the family difference is again null: ${f(nm['corr'], 2, True)}$ (${cii(*nm['corr_ci'])}$) in the correlation, "
                          f"${f(nm['precision'], 3, True)}$ (${cii(*nm['precision_ci'], 3)}$) in precision, and "
                          f"${f(lnf['leniency'], 3, True)}$ (${cii(*lnf['ci'], 3)}$) in own-family leniency.")

    # E7, E8
    e7 = FI("e7")
    need("E7", f"correctness ($p={f(e7['correct']['p_value'])}$) or in the schema check's accept bit ($p={f(e7['accept_v2']['p_value'])}$)")
    e8 = FI("e8")["v4_judge_same_family"]
    need("E8 attempts", f"(${e8['stop_and_ship']['attempts']:.1f}$ per pair)")
    need("E8 s&s", f"for ${f(e8['stop_and_ship']['yield'], 3)}$ of pairs at precision ${f(e8['stop_and_ship']['precision'], 3)}$")
    need("E8 sel", f"correct for ${f(e8['selection_matched']['yield'], 3)}$, a yield gain of ${f(e8['diff_yield'], 3, True)}$ (${cii(*e8['diff_yield_ci'], 3)}$)")
    need("E8 prec", f"lower by ${f(-e8['diff_precision'], 3)}$ (${cii(*e8['diff_precision_ci'], 3)}$)")
    need("E8 thr prec", f"(${f(e8['diff_precision_thresholded'], 3, True)}$, ${cii(*e8['diff_precision_thresholded_ci'], 3)}$)")
    need("E8 thr yield", f"${f(-e8['diff_yield_thresholded'], 3)}$ less yield (${cii(*e8['diff_yield_thresholded_ci'], 3)}$)")

    # E9, Holm
    r9 = J(A + "results/e9_review_e11.json")
    cat = r9["summary"]["accepted_wrong"]["categories"]
    ok(cat["A3-seen"] == 3 and cat["A3-subtle"] == 6 and cat["A3-unseen"] == 2 and cat["A4"] == 3 and cat["A2"] == 3
       and cat["A6"] == 2 and cat["A1"] == 1 and sum(cat.values()) == 20, "E9 categories")
    ok(r9["summary"]["abandoned_first"]["categories"] == {"B1": 9, "B2": 6, "B4": 5}, "E9 abandoned")
    ok(sum(1 for x in r9["abandoned_first"] if x["category"] == "B1" and max(x["p_by_agent"].values()) == 0) == 8, "eight never solved")
    need("E9 text", "eleven are figures")
    h = FI("holm")
    need("Holm E8 yield-only", f"does not ($p={f(h['v4_judge_same_family']['E8']['p_holm'])}$)")
    vals = []
    for src in (FI("holm"), F("holm")):
        for k, v in src.items():
            if k == "note":
                continue
            vals += [v["E4c"]["p_holm"], v["E6"]["p_holm"]]
            ok(v["E4b"]["reject_at_05"] and v["E3"]["reject_at_05"] and not v["E4c"]["reject_at_05"]
               and not v["E6"]["reject_at_05"] and v["E8"]["reject_at_05"] == k.endswith("any_difference"), f"holm {k}")
    need("Holm min", f"adjusted $p\\geq{f(min(vals))}$")
    return out


_norm = lambda t: re.sub(r"\s+", " ", t)


def _pattern(s):
    return re.compile(r"\s+".join(re.escape(w) for w in s.split()))


def check(pairs, tex=None):
    tex = tex if tex is not None else open(TEX, encoding="utf-8").read()
    texn = _norm(tex)
    misses = [(lab, s) for lab, s in pairs if _norm(s) not in texn]
    # the E3 table rows, cell by cell
    e3 = json.load(open(A + "results_e11FI/e3.json"))["v4_judge_same_family"]["3"]
    for pol, label in (("UNIFORM", "\\textsc{Uniform} (benchmark protocol)"), ("ADAPTIVE", "Difficulty-adaptive, label-free"),
                       ("INDEX_q", "\\textsc{Index}$(\\hat q)$, no deconf."), ("INDEX_r", "\\textsc{Index}$(\\hat r)$, cross-fitted"),
                       ("ORACLE_r", "\\textsc{Oracle}$(r)$, gold labels")):
        x = e3[pol]
        line = next(l for l in tex.splitlines() if l.startswith(label))
        got = [c.strip() for c in line.split("&")][1:]
        want_d = "---" if pol == "UNIFORM" else f"${x['delta_yield']:+d}$ [${round(x['delta_yield_ci'][0]):d}$, ${round(x['delta_yield_ci'][1]):d}$]"
        want = [f"${x['yield']}$", f"${x['precision']:.3f}$", f"${x['coverage']:.3f}$", want_d, f"${x['truncation_rate']:.2f}$ \\\\"]
        if got != want:
            misses.append((f"E3 row {pol}", str(want)))
    return misses


def refill(old_pairs, new_pairs):
    """Rewrite every string that changed between two result sets."""
    tex = open(TEX, encoding="utf-8").read()
    changed = []
    for (lab, o), (lab2, n) in zip(old_pairs, new_pairs):
        assert lab == lab2
        if o == n:
            continue
        hits = _pattern(o).findall(tex)
        assert len(hits) == 1, (lab, len(hits), o)
        tex = _pattern(o).sub(lambda m: n, tex, count=1)
        changed.append((lab, o, n))
    open(TEX, "w", encoding="utf-8").write(tex)
    return changed


if __name__ == "__main__":
    import sys
    pairs = collect(A + "results_e11FI", A + "results_e11F")
    misses = check(pairs)
    print(f"{len(pairs) + 5 - len(misses)}/{len(pairs) + 5} strings and rows found")
    for m in misses:
        print("  MISSING", m[0], repr(m[1])[:120])
    sys.exit(1 if misses else 0)
