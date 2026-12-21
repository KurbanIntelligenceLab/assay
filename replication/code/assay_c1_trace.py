"""assay_c1_trace.py -- trace every measured number in the Version 2 manuscript to
the regenerated result files (REDFLAGS C1, T11).

    python3 assay_c1_trace.py --root ../c1_rerun_20260927 \
        --paper ../version2_working [--out-json ../C1_TRACE.json] [--out-csv ../C1_TRACE.csv]

--root holds the outputs of a fresh pipeline run (results/, results_e11F/,
results_e11FI/) plus the logs they were computed from; --paper holds
assay_main.tex, assay_appendix.tex and assay_abstract_openreview.txt. Each entry
below is one sentence or table row of the paper: a context string with `{}` where
a number is printed (`{w}` for a number written as a word), the values the
result files give for those slots, the formatter the paper uses, and the source.
The script finds every occurrence of the context in the paper, reads the printed
values, and compares them with the regenerated ones. A context that is no longer
found is reported, never skipped. Entries marked `claim` assert a qualitative
statement the paper makes (e.g. "every margin excludes zero") against the files.
Exit status is non-zero on any mismatch, missing context or failed claim.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re

WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 20: "twenty"}
NUM = r"([+\-]?\d[\d,]*(?:\.\d+)?)"
WORD = r"([A-Za-z]+)"


def f(d, sign=False):
    return (lambda x: f"{x:+.{d}f}") if sign else (lambda x: f"{x:.{d}f}")


f2, f3, s2, s3 = f(2), f(3), f(2, True), f(3, True)
pct = lambda x: f"{round(100 * x):d}"
dint = lambda x: f"{int(round(x)):d}"
sint = lambda x: f"{int(round(x)):+d}"
kint = lambda x: f"{int(round(x)):,}"
word = lambda x: WORDS[int(x)]
Word = lambda x: WORDS[int(x)].capitalize()


def normalize(text):
    """Collapse whitespace; keep a map from normalized offsets to 1-based lines."""
    out, lines, line, prev_space = [], [], 1, False
    for ch in text:
        if ch == "\n":
            line += 1
        if ch.isspace():
            if not prev_space:
                out.append(" "); lines.append(line)
            prev_space = True
        else:
            out.append(ch); lines.append(line); prev_space = False
    return "".join(out), lines


def pattern(ctx):
    parts = re.split(r"(\{\}|\{w\})", ctx)
    rx = []
    for p in parts:
        if p == "{}":
            rx.append(NUM)
        elif p == "{w}":
            rx.append(WORD)
        else:
            rx.append(r"\s*".join(re.escape(w) for w in re.split(r"\s+", p)) if p.strip() else (r"\s*" if p else ""))
    return re.compile("".join(rx))


def build(R, E):
    """(entries, claims). R(dir, stage) loads a regenerated result file; E holds
    everything else the entries need (log sums, manifests, hand coding, timing)."""
    FI = lambda s: R("results_e11FI", s)
    F = lambda s: R("results_e11F", s)
    E1 = lambda s: R("results", s)
    e2, e2F = FI("e2"), F("e2")
    V = {"v1": "v1_executes", "v2": "v2_schema", "v4": "v4_judge_same_family", "v5": "v5_judge_cross_family",
         "v6": "v6_schema_or_cross"}
    al = {k: e2[v]["alpha"] for k, v in V.items()}
    e11 = E1("e11")
    sc = e11["scaffold_within_judge_model"]["FI"]
    wa = [sc[j][b]["wrong_alpha"] for j in sc for b in sc[j]]
    ce = [sc[j][b]["correct_eta"] for j in sc for b in sc[j]]
    b = FI("e4b"); b4, b5, b1 = b[V["v4"]], b[V["v5"]], b[V["v1"]]
    e4, t4 = FI("e4"), FI("e4table")
    e5 = FI("e5"); cs = e5["cap_sweep"]
    c = FI("e4c")[V["v4"]]
    e6, e6nf = F("e6"), F("e6nf")
    e7, e8, e8v5 = FI("e7"), FI("e8")[V["v4"]], FI("e8")[V["v5"]]
    e3 = FI("e3"); p3 = e3[V["v4"]][str(e3["primary_budget_per_task"])]
    p3v5 = e3[V["v5"]][str(e3["primary_budget_per_task"])]
    usd = e3["usd_budget"]
    hFI, hF = FI("holm"), F("holm")
    r89 = FI("robust89")
    seen = e11["seeing_sonnet_FI_minus_F"]
    ds_fig = e11["summary_vs_files_F_minus_E1"]["deepseek/deepseek-v4-pro-0813"]["figure"]
    len_all, len_nf = e11["family_own_leniency_F"]["all"]["wrong_alpha"], e11["family_own_leniency_F"]["nonfigure"]["wrong_alpha"]
    rv = E["review"]["summary"]; cat, ab = rv["accepted_wrong"]["categories"], rv["abandoned_first"]["categories"]
    nc = e5["negative_control"]["v4"][-1]
    rm = [x["within_task_margin"] for x in e5["real_within_task_margin"].values()]
    tr = [t for v in (V["v4"], V["v5"]) for t in e2[v]["transfer_by_domain"].values()]
    n_tr = sum(t["eta_transfers"] + t["alpha_transfers"] for t in tr)
    tr_miss = [(t[f"{k}_heldout_ci"][0] - t[f"{k}_from_others"]) if t[f"{k}_from_others"] < t[f"{k}_heldout_ci"][0]
               else (t[f"{k}_from_others"] - t[f"{k}_heldout_ci"][1]) for t in tr for k in ("eta", "alpha") if not t[f"{k}_transfers"]]
    loco = [r["paired_diff"] for r in t4["leave_one_check_out"].values()]
    n_boot, n_boot_e3 = E["cfg"]["analysis"]["bootstrap"]["resamples"], 300
    fig = E["tasks"]["figure"]
    fa, ja = [al["v1"], al["v2"]], [al["v4"], al["v5"]]
    rowsA = {"executes": "v1", "output schema valid": "v2", "same-family judge": "v4", "cross-family judge": "v5"}
    T = "main"; A = "appendix"; O = "abstract_txt"
    S = lambda *p: " / ".join(p)
    ent = []
    add = lambda doc, loc, ctx, vals, src: ent.append({"doc": doc, "loc": loc, "ctx": ctx, "vals": vals, "src": src})

    # ---------------------------------------------------------------- abstract / intro
    add(T, "Abstract; Sec. 1", "checks on {} logged attempts by {w} LLM agents on {} scientific coding tasks",
        [(E["n_rows"], kint), (E["n_agents"], word), (E["n_tasks"], dint)], "results/attempts.jsonl")
    for doc, ctx in ((T, r"Execution and schema checks accept {}--{}\% of wrong attempts and LLM judges {}--{}\%"),
                     (T, r"accept a large share of the attempts the benchmark grades wrong: {}--{}\% for execution and schema checks and {}--{}\% for LLM judges"),
                     (T, r"The free checks accept {}--{}\% of the programs the benchmark grades wrong and the judges {}--{}\%"),
                     (O, "Execution and schema checks accept {}--{}% of wrong attempts and LLM judges {}--{}%")):
        add(doc, "Abstract / C2 / Table 1 caption", ctx, [(min(fa), pct), (max(fa), pct), (min(ja), pct), (max(ja), pct)],
            "results_e11FI/e2.json v1,v2,v4,v5 .alpha")
    for doc in (T, O):
        add(doc, "Abstract; Sec. 1 C2", "wrong attempts {}--{} more often than a direct agent's",
            [(min(x["self_debug_minus_direct"] for x in wa), f2), (max(x["self_debug_minus_direct"] for x in wa), f2)],
            "results/e11.json scaffold_within_judge_model.FI.*.*.wrong_alpha")
        add(doc, "Abstract; Sec. 1 C1", "(${}$ [${}$, ${}$] against ${}$" if doc == T else "({} [{}, {}] against {}",
            [(b4["slope_measured"], f2), (b4["slope_measured_ci"][0], f2), (b4["slope_measured_ci"][1], f2), (b4["slope_predicted"], f2)],
            "results_e11FI/e4b.json v4 slope_measured(_ci), slope_predicted")
        add(doc, "Abstract; Sec. 1 C1", "from {} of attempts in the hardest fifth of agent--task pairs to {} in the easiest",
            [(b4["strata"][0]["measured"], f2), (b4["strata"][-1]["measured"], f2)], "results_e11FI/e4b.json v4 strata[0,4].measured")
    add(O, "Abstract", "checks on {} logged attempts by {w} LLM agents on {} scientific coding tasks",
        [(E["n_rows"], kint), (E["n_agents"], word), (E["n_tasks"], dint)], "results/attempts.jsonl")
    add(T, "Sec. 1 C1", "the limit misses it by {} at $K={}$",
        [(-cs["3"]["paired_diff_if_cap_ignored"], f2), (3, dint)], "results_e11FI/e5.json cap_sweep.3.paired_diff_if_cap_ignored")
    add(T, "Sec. 1 C1", "(mean difference ${}$, minimum detectable {})",
        [(e4["observed"]["paired_diff"], s3), (e4["null"]["mde_paired_diff_80pct"], f3)], "results_e11FI/e4.json observed.paired_diff, null.mde")
    add(T, "Sec. 1 C2", "differs by at most {}", [(max(abs(x["self_debug_minus_direct"]) for x in ce), f2)],
        "results/e11.json scaffold_within_judge_model.FI.*.*.correct_eta")
    add(T, "Sec. 1", "We apply it to {w} LLM agents", [(E["n_agents"], word)], "results/e1_manifest.json agents")
    add(T, "Sec. 1", "on the {} ScienceAgentBench tasks", [(E["n_tasks"], dint)], "results/e1_manifest.json n_tasks")
    add(T, "Fig. 2 caption", r"($\hat\eta={}$, $\hat\alpha={}$--${}$)",
        [(e2[V["v4"]]["eta"], f2), (min(ja), f2), (max(ja), f2)], "results_e11FI/e2.json v4.eta, v4/v5 alpha")

    # ---------------------------------------------------------------- 5.1 setup
    add(T, "Sec. 5.1", "We use the {} tasks of ScienceAgentBench", [(E["n_tasks"], dint)], "results/e1_manifest.json")
    add(T, "Sec. 5.1", "so on the {} figure tasks a gold label", [(len(fig), dint)], "results/attempts.jsonl figure_task")
    add(T, "Sec. 5.1", "The logging pass ran $N={}$ attempts per pair on {}--{} September 2026 at temperature {}",
        [(E["manifest"]["attempts_per_pair"], dint), (E["timing"]["first_day"], dint), (E["timing"]["last_day"], dint),
         (E["temperature"], lambda x: f"{x:g}")], "results/e1_manifest.json; Big Red Slurm logs of job 8307440 and rerun 8312403")
    add(T, "Sec. 5.1", r"It produced {} attempts and {}M solver tokens for \${}",
        [(E["n_rows"], kint), (E["solver_tokens"] / 1e6, lambda x: f"{x:.1f}"), (E["usd"], f2)],
        "results/attempts.jsonl sum(cost.solver_tokens), sum(usd)")
    add(T, "Sec. 5.1", r"We therefore re-judged all {} attempts on the files as produced ({} calls, \${}; Appendix~A.8)",
        [(E["n_rows"], kint), (E["e11_man"]["calls_recorded"], kint), (E["e11_man"]["spent_usd"], f2)],
        "results/e11_rejudge_manifest.json calls_recorded, spent_usd; results/e11_rejudge.jsonl")
    add(T, "Sec. 5.1", "{} of the {} tasks ({} attempts) deliver one",
        [(len(fig), dint), (E["n_tasks"], dint), (E["tasks"]["figure_attempts"], kint)], "results/attempts.jsonl figure_task")
    add(T, "Sec. 5.1", "On {} figure attempts, showing Claude the image lowers its false-accept rate from {} to {} and raises its margin by {} [{}, {}], changing {}\\% of its decisions against {}\\% for a plain re-test",
        [(seen["n"], kint), (seen["alpha"][0], f2), (seen["alpha"][1], f2), (seen["margin_change"], f2),
         (seen["margin_change_ci"][0], f2), (seen["margin_change_ci"][1], f2), (seen["accept_flip_rate"], pct),
         (e11["retest_noise_F"]["anthropic/claude-sonnet-5"]["accept_flip_rate"], pct)],
        "results/e11.json seeing_sonnet_FI_minus_F; retest_noise_F.claude")
    add(T, "Sec. 5.1", r"On figure attempts DeepSeek accepts {}\% of correct and {}\% of wrong attempts",
        [(ds_fig["eta"][1], pct), (ds_fig["alpha"][1], pct)], "results/e11.json summary_vs_files_F_minus_E1.deepseek.figure eta[1], alpha[1] (F)")
    add(T, "Sec. 5.1", "The {} tasks come from {} source repositories", [(E["n_tasks"], dint), (E["tasks"]["repositories"], dint)],
        "data/task_to_publication.json")
    add(T, "Sec. 5.1", "The {w}-test Holm family", [(len(hFI[V["v4"]]), word)], "results_e11FI/holm.json")

    # ---------------------------------------------------------------- Table 1 and 5.2
    for lab, k in rowsA.items():
        x = e2[V[k]]
        tok = x["check_tokens_per_attempt"]
        add(T, "Table 1 A", f"& {lab} & {{}} & {{}} & {{}} [{{}}, {{}}] & {{}}",
            [(x["eta"], f2), (x["alpha"], f2), (x["margin"], f2), (x["margin_ci"][0], f2), (x["margin_ci"][1], f2), (tok, kint)],
            f"results_e11FI/e2.json {V[k]}")
    x = e2[V["v6"]]
    add(T, "Table 1 A", r"& $v_2\vee v_5$ & {} & {} & {} [{}, {}] & {}",
        [(x["eta"], f2), (x["alpha"], f2), (x["margin"], f2), (x["margin_ci"][0], f2), (x["margin_ci"][1], f2),
         (x["check_tokens_per_attempt"], kint)], "results_e11FI/e2.json v6_schema_or_cross")
    add(T, "Table 1 notes", "cluster bootstrap over {} repositories", [(E["tasks"]["repositories"], dint)], "data/task_to_publication.json")
    add(T, "Sec. 5.2", r"so do {}--{}\% of the programs the benchmark grades wrong. The judges accept {} of correct attempts and {} ($v_4$) or {} ($v_5$) of wrong ones, at about {} tokens (\${}) per call",
        [(min(fa), pct), (max(fa), pct), (e2[V["v4"]]["eta"], f2), (al["v4"], f2), (al["v5"], f2),
         (round((e2[V["v4"]]["check_tokens_per_attempt"] + e2[V["v5"]]["check_tokens_per_attempt"]) / 2, -2), kint),
         ((e2[V["v4"]]["check_usd_per_attempt"] + e2[V["v5"]]["check_usd_per_attempt"]) / 2, f3)],
        "results_e11FI/e2.json v4,v5 eta/alpha/check_tokens/check_usd")
    add(T, "Sec. 5.2", "in {} of {} for the judges, missing by at most {}",
        [(n_tr, dint), (16, dint), (math.ceil(max(tr_miss) * 100) / 100, f2)], "results_e11FI/e2.json transfer_by_domain (v4, v5)")
    add(T, "Sec. 5.2", "on the same tasks, by {}--{} (all four intervals above zero), while acceptance of correct attempts moves by at most {}",
        [(min(x["self_debug_minus_direct"] for x in wa), f2), (max(x["self_debug_minus_direct"] for x in wa), f2),
         (max(abs(x["self_debug_minus_direct"]) for x in ce), f2)], "results/e11.json scaffold_within_judge_model.FI")
    n_fig = sum(v for k, v in cat.items() if k.startswith("A3"))
    add(T, "Sec. 5.2", "We manually reviewed {w} false accepts", [(rv["accepted_wrong"]["n"], word)],
        "results/e9_review_e11.json (hand coding)")
    add(T, "Sec. 5.2", "{w} are figures, whose errors mostly show only beside the reference. Of the other {w}, {w} are disputable, since {w} break an output contract the instruction never states and {w} are correct work",
        [(n_fig, Word), (rv["accepted_wrong"]["n"] - n_fig, word), (cat["A4"] + cat["A6"], word), (cat["A4"], word), (cat["A6"], word)],
        "results/e9_review_e11.json summary.accepted_wrong.categories")

    # ---------------------------------------------------------------- 5.3 forfeiture
    pre, hv, vt = e4["as_preregistered"], t4["pooled_other_split"], E["validation"]
    shipped = next(r for r in vt["rows"] if "AS SHIPPED" in r["label"])
    add(T, "Sec. 5.3 planned test", "full-input logs it returned ${}$ against [{}, {}] and rejected",
        [(pre["paired_diff"], f3), (pre["null_ci"][0], f3), (pre["null_ci"][1], f3)],
        "results_e11FI/e4.json as_preregistered (halves + pooled plug-in + conditional parametric null = the planned test)")
    for doc, loc in ((T, "Sec. 5.3 planned test"), (A, "A.5 production validation")):
        add(doc, loc, "rejected {} of {} heterogeneous datasets", [(shipped["refuted"], dint), (shipped["reps"], dint)],
            "results/e4_validation.json row 'AS SHIPPED' (assay_e4_validate.py; planted logs, not regenerated here)")
    add(T, "Sec. 5.3 split-half revision", "split-half revision returned ${}$, with observed CI [${}$, {}] and permutation-null interval [${}$, ${}$]",
        [(hv["paired_diff"], f3), (hv["paired_diff_ci"][0], f3), (hv["paired_diff_ci"][1], f3), (hv["null_ci"][0], f3), (hv["null_ci"][1], f3)],
        "results_e11FI/e4table.json pooled_other_split (halves, per-pair, permutation null)")
    add(T, "Table 2 split-half row", "revised, split halves & ${}$ & [${}$, {}] & [${}$, ${}$]",
        [(hv["paired_diff"], s3), (hv["paired_diff_ci"][0], f3), (hv["paired_diff_ci"][1], f3), (hv["null_ci"][0], f3), (hv["null_ci"][1], f3)],
        "results_e11FI/e4table.json pooled_other_split")
    add(T, "Table 2 notes", r"$2.8\times{}={}$, reported as {}",
        [(e4["null"]["paired_diff_null_sd"], f(6)), (2.8 * e4["null"]["paired_diff_null_sd"], f(5)), (e4["null"]["mde_paired_diff_80pct"], f3)],
        "results_e11FI/e4.json null.paired_diff_null_sd, null.mde_paired_diff_80pct")
    add(T, "Table 2 notes", "The original planned pooled/conditional test returned ${}$; its current output does not store an observed bootstrap CI, and its parametric-null interval is [{}, {}]",
        [(pre["paired_diff"], f3), (pre["null_ci"][0], f3), (pre["null_ci"][1], f3)], "results_e11FI/e4.json as_preregistered")
    add(T, "Sec. 5.1 deviations", "production used threshold {} for both judges without calibration (means {} and {})",
        [(E["manifest"]["judge_accept_threshold"], dint), (e6[V["v4"]]["mean_alpha"], f2), (e6[V["v5"]]["mean_alpha"], f2)],
        "results/e1_manifest.json judge_accept_threshold; results_e11F/e6.json mean_alpha")
    add(A, "A.6 family comparison", "the fixed score threshold of {} to both judges, without threshold calibration; their resulting means were {} and {}",
        [(E["manifest"]["judge_accept_threshold"], dint), (e6[V["v4"]]["mean_alpha"], f2), (e6[V["v5"]]["mean_alpha"], f2)],
        "results/e1_manifest.json judge_accept_threshold; results_e11F/e6.json mean_alpha")
    add(A, "A.5 production validation", "the {}, {}, {} and {} counts above are the independent implementation",
        [(29, dint), (28, dint), (42, dint), (57, dint)], "synthetic: assay_e4_audit.py calibration (code/e4_calibration_output.txt), not a log value")
    rows2 = {r"\textbf{Pooled (primary)}": t4["pooled"], r"$v_1$ executes": t4["per_check"][V["v1"]],
             r"$v_2$ schema valid": t4["per_check"][V["v2"]], r"$v_4$ same-family judge": t4["per_check"][V["v4"]],
             r"$v_5$ cross-family judge": t4["per_check"][V["v5"]], "same-attempt stratifier": t4["same_attempt_stratifier"],
             r"persistence limit $K{=}3$": t4["cap_3"]}
    for lab, r in rows2.items():
        add(T, "Table 2", f"{lab} & ${{}}$ & [${{}}$, {{}}] & [${{}}$, {{}}]",
            [(r["paired_diff"], s3), (r["paired_diff_ci"][0], f3), (r["paired_diff_ci"][1], f3), (r["null_ci"][0], f3), (r["null_ci"][1], f3)],
            f"results_e11FI/e4table.json {lab}")
    r = t4["per_check"][V["v6"]]
    add(T, "Table 2", r"$v_6$ $v_2\vee v_5$ & ${}$",
        [(r["paired_diff"], s3)], "results_e11FI/e4table.json per_check.v6")
    add(T, "Table 2", r"$v_6$ $v_2\vee v_5$ & ${}$ & [${}$, {}] & [${}$, {}]",
        [(r["paired_diff"], s3), (r["paired_diff_ci"][0], f3), (r["paired_diff_ci"][1], f3), (r["null_ci"][0], f3), (r["null_ci"][1], f3)],
        "results_e11FI/e4table.json per_check.v6")
    add(T, "Table 2 notes", "Cells are check-by-stratum: {} cells, {} pairs",
        [(e4["n_cells"], dint), (e4["pair_set"]["n_pairs_analysed"], dint)], "results_e11FI/e4.json n_cells, pair_set")
    add(T, "Table 2 notes", "interval of {} within-pair permutations of attempt order; CIs resample repositories ({} draws). The minimum detectable difference at {}\\% power",
        [(e4["null"]["n_sim"], dint), (n_boot, kint), (80, dint)],
        "results_e11FI/e4.json null.n_sim, null.mde; configs/default.yaml bootstrap.resamples")
    add(T, "Sec. 5.3", "The pooled difference is ${}$ [${}$, ${}$], inside its null [${}$, ${}$]",
        [(t4["pooled"]["paired_diff"], s3), (t4["pooled"]["paired_diff_ci"][0], f3), (t4["pooled"]["paired_diff_ci"][1], f3),
         (t4["pooled"]["null_ci"][0], f3), (t4["pooled"]["null_ci"][1], f3)], "results_e11FI/e4table.json pooled")
    add(T, "Sec. 5.3", "across cells is {} against a null of [{}, {}]",
        [(t4["pooled"]["ols_slope"], f2), (t4["pooled"]["ols_slope_null_ci"][0], f2), (t4["pooled"]["ols_slope_null_ci"][1], f2)],
        "results_e11FI/e4table.json pooled.ols_slope(_null_ci)")
    add(T, "Sec. 5.3", "when any one check (${}$ to ${}$)", [(min(loco), s3), (max(loco), s3)],
        "results_e11FI/e4table.json leave_one_check_out")
    add(T, "Sec. 5.3", "without the {} tasks whose reference solution fails the benchmark's own grader (${}$",
        [(len(r89["tasks_dropped"]), dint), (r89["e4"]["paired_diff"], s3)], "results_e11FI/robust89.json e4.paired_diff")
    add(T, "Sec. 5.3", "own grader (${}$, null [${}$, ${}$])",
        [(r89["e4"]["paired_diff"], s3), (r89["e4"]["null_ci"][0], f3), (r89["e4"]["null_ci"][1], f3)],
        "results_e11FI/robust89.json e4.null_ci (a NULL interval, not a CI)")
    add(T, "Sec. 5.3", "${}$ predicted for the same-family judge, ${}$ [${}$, ${}$] against ${}$ for the cross-family judge, and ${}$ [${}$, ${}$] against ${}$ for $v_1$",
        [(b4["slope_predicted"], f2), (b5["slope_measured"], f2), (b5["slope_measured_ci"][0], f2), (b5["slope_measured_ci"][1], f2),
         (b5["slope_predicted"], f2), (b1["slope_measured"], f2), (b1["slope_measured_ci"][0], f2), (b1["slope_measured_ci"][1], f2),
         (b1["slope_predicted"], f2)], "results_e11FI/e4b.json v4,v5,v1 slopes and slope_measured_ci")
    add(T, "Sec. 5.3 yield/attempt", r"climbs from {} to {} across {w} strata of $\hat\alpha$",
        [(c["strata"][0]["ratio"], f2), (c["strata"][-1]["ratio"], f2), (len(c["strata"]), word)], "results_e11FI/e4c.json v4 strata.ratio")
    add(T, "Sec. 5.3 yield/attempt", "climb alike ({} to {})", [(c["ratio_null_mean"][0], f2), (c["ratio_null_mean"][-1], f2)],
        "results_e11FI/e4c.json v4 ratio_null_mean")
    add(T, "Sec. 5.3 yield/attempt", "the ratios are {}, {}, {}, {} and {}, the slope ({}) lies inside its order-free interval [{}, {}]",
        [(s["ratio_vs_orderfree"], f2) for s in c["strata"]] + [(c["slope"], f2), (c["slope_null_ci"][0], f2), (c["slope_null_ci"][1], f2)],
        "results_e11FI/e4c.json v4 ratio_vs_orderfree, slope, slope_null_ci")
    add(T, "Sec. 5.3 yield/attempt", "correct shipments per attempt, {}, lies inside its permutation interval [{}, {}] ($p={}$)",
        [(c["yield_rate"], f3), (c["yield_rate_null_ci"][0], f3), (c["yield_rate_null_ci"][1], f3), (c["yield_rate_p"], f2)],
        "results_e11FI/e4c.json v4 yield_rate(_null_ci, _p)")
    add(T, "Sec. 5.3 cap", "A cap sweep at $K={},{},{}$ leaves the paired difference inside its null (${}$, ${}$, ${}$)",
        [(3, dint), (5, dint), (10, dint), (cs["3"]["paired_diff"], s3), (cs["5"]["paired_diff"], s3), (cs["10"]["paired_diff"], s3)],
        "results_e11FI/e5.json cap_sweep.*.paired_diff")
    add(T, "Sec. 5.3 cap", "misses by ${}$, ${}$ and ${}$",
        [(cs["3"]["paired_diff_if_cap_ignored"], f2), (cs["5"]["paired_diff_if_cap_ignored"], f2), (cs["10"]["paired_diff_if_cap_ignored"], f2)],
        "results_e11FI/e5.json cap_sweep.*.paired_diff_if_cap_ignored")
    add(T, "Sec. 5.3 controls", r"score threshold of {}, where $\hat\alpha={}$ and measured forfeiture is {} against {} predicted",
        [(nc["threshold"], dint), (nc["alpha"], f3), (nc["withdrawal_measured"], f3), (nc["withdrawal_predicted"], f3)],
        "results_e11FI/e5.json negative_control.v4[threshold 90]")
    pl = e5["shuffle_placebo"]
    add(T, "Sec. 5.3 controls", r"(means within $\pm{}$ over {} shuffles), where the real within-task margins are {}--{} ($p={}$)",
        [(math.ceil(max(abs(x["within_margin_mean"]) for x in pl.values()) * 1000) / 1000, f3),
         (min(x["shuffles"] for x in pl.values()), dint), (min(rm), f2), (max(rm), f2),
         (max(x["permutation_p"] for x in e5["real_within_task_margin"].values()), f3)],
        "results_e11FI/e5.json shuffle_placebo, real_within_task_margin")
    add(T, "Sec. 5.3 controls", "finds no trend in correctness ($p={}$) or in the schema check's accept bit ($p={}$)",
        [(e7["correct"]["p_value"], f2), (e7["accept_v2"]["p_value"], f2)], "results_e11FI/e7.json")

    # ---------------------------------------------------------------- 5.4
    add(T, "Sec. 5.4 E8", "at matched expected attempts ({} per pair; cap {w}) with selection ranked by the judge's score, mixing best-of-{} and best-of-{}",
        [(e8["stop_and_ship"]["attempts"], lambda x: f"{x:.1f}"), (10, word), (math.floor(e8["stop_and_ship"]["attempts"]), dint),
         (math.ceil(e8["stop_and_ship"]["attempts"]), dint)], "results_e11FI/e8.json v4 stop_and_ship.attempts; e8.json cap")
    add(T, "Sec. 5.4 E8", "ships a correct artifact for {} of pairs at precision {}. Selection that always ships is correct for {} of pairs, a yield difference of ${}$ [${}$, ${}$], at a precision difference of ${}$ [${}$, ${}$]",
        [(e8["stop_and_ship"]["yield"], f3), (e8["stop_and_ship"]["precision"], f3), (e8["selection_matched"]["yield"], f3),
         (e8["diff_yield"], s3), (e8["diff_yield_ci"][0], f3), (e8["diff_yield_ci"][1], f3),
         (e8["diff_precision"], f3), (e8["diff_precision_ci"][0], f3), (e8["diff_precision_ci"][1], f3)], "results_e11FI/e8.json v4")
    add(T, "Sec. 5.4 E8", "matches stop-and-ship's precision (${}$ [${}$, ${}$]) at a yield difference of ${}$ [${}$, ${}$]",
        [(e8["diff_precision_thresholded"], s3), (e8["diff_precision_thresholded_ci"][0], f3), (e8["diff_precision_thresholded_ci"][1], f3),
         (e8["diff_yield_thresholded"], f3), (e8["diff_yield_thresholded_ci"][0], f3), (e8["diff_yield_thresholded_ci"][1], f3)],
        "results_e11FI/e8.json v4 *_thresholded")
    add(T, "Table 3 caption", "Allocation at {w} attempts per pair ({} attempts)",
        [(e3["primary_budget_per_task"], word), (e3["primary_budget_per_task"] * p3["UNIFORM"]["tasks"], kint)], "results_e11FI/e3.json v4[3]")
    t16 = E["v2"]("T16")["tables"]["PROD_logged_order"][V["v4"]]["3"]
    for lab, pol in ((r"\textsc{Uniform}", "UNIFORM"), ("Adaptive", "ADAPTIVE"), ("Rotation", "FEWEST"), (r"\textsc{Index}", "INDEX_q"), (r"\textsc{Oracle}", "ORACLE_r")):
        x = dict(t16[pol])
        if pol != "FEWEST":
            assert x["yield"] == p3[pol]["yield"] and abs(x["precision"] - p3[pol]["precision"]) < 5e-4, pol   # T16 = production e3.json
        if pol != "UNIFORM":
            x["delta_yield"], x["delta_yield_ci"] = x["delta_vs_UNIFORM"], x["delta_vs_UNIFORM_ci"]
        if pol == "UNIFORM":
            add(T, "Table 3", f"{lab} & {{}} & {{}} & {{}} & -- & {{}}",
                [(x["yield"], dint), (x["precision"], f3), (x["coverage"], f3), (x["truncation_rate"], f2)], f"results_v2/T16 PROD_logged_order v4 B=3 {pol}")
        else:
            ci = "[${}$, ${}$]" if x["delta_yield_ci"][0] < 0 else "[{}, {}]"
            add(T, "Table 3", f"{lab} & {{}} & {{}} & {{}} & ${{}}$ {ci} & {{}}",
                [(x["yield"], dint), (x["precision"], f3), (x["coverage"], f3), (x["delta_yield"], sint),
                 (x["delta_yield_ci"][0], dint), (x["delta_yield_ci"][1], dint), (x["truncation_rate"], f2)], f"results_v2/T16 PROD_logged_order v4 B=3 {pol} (4,000 resamples)")
    T16 = E["v2"]("T16")
    add(T, "Table 3 notes", "Yield: correct shipments over {} pairs", [(p3["UNIFORM"]["tasks"], dint)], "results_e11FI/e3.json")
    add(T, "Table 3 notes", "repository bootstrap ({} draws)", [(T16["settings"]["n_boot"], kint)], "results_v2/T16 settings.n_boot")
    add(T, "Sec. 5.4 E3", "the \\textsc{Index} policy ships {} correct artifacts against {} for the uniform protocol and {} for the oracle; the difficulty-adaptive policy ships {}",
        [(p3["INDEX_q"]["yield"], dint), (p3["UNIFORM"]["yield"], dint), (p3["ORACLE_r"]["yield"], dint), (p3["ADAPTIVE"]["yield"], dint)],
        "results_e11FI/e3.json v4[3]")
    B3 = T16["tables"]["PROD_logged_order"][V["v4"]]["3"]; D3 = T16["tables"]["DISJ"][V["v4"]]["3"]
    add(T, "Sec. 5.4 E3", "the uniform cap leaves {} of {} attempts unspent, rotation without a cap ships {}, and the ranking adds ${}$ [${}$, {}]",
        [(3 * p3["UNIFORM"]["tasks"] - B3["UNIFORM"]["spent"], kint), (3 * p3["UNIFORM"]["tasks"], kint), (B3["FEWEST"]["yield"], dint),
         (B3["INDEX_q"]["delta_vs_FEWEST"], sint), (B3["INDEX_q"]["delta_vs_FEWEST_ci"][0], dint), (B3["INDEX_q"]["delta_vs_FEWEST_ci"][1], dint)],
        "results_v2/T16 PROD_logged_order v4 B=3 (UNIFORM.spent, FEWEST, INDEX_q vs FEWEST)")
    add(T, "Sec. 5.4 E3", "(an online index, ${}$ [{}, {}]; ranking on a pair's first five attempts and replaying its last five, ${}$ [{}, {}])",
        [(B3["ONLINE_PM"]["delta_vs_UNIFORM"], sint), (B3["ONLINE_PM"]["delta_vs_UNIFORM_ci"][0], dint), (B3["ONLINE_PM"]["delta_vs_UNIFORM_ci"][1], dint),
         (D3["INDEX_own"]["delta_vs_UNIFORM"], lambda x: f"{x:+.1f}"), (D3["INDEX_own"]["delta_vs_UNIFORM_ci"][0], lambda x: f"{x:.1f}"),
         (D3["INDEX_own"]["delta_vs_UNIFORM_ci"][1], lambda x: f"{x:.1f}")], "results_v2/T16 ONLINE_PM (B=3); DISJ INDEX_own (B=3)")
    V5 = T16["tables"]["PROD_logged_order"][V["v5"]]["3"]["INDEX_r"]
    add(T, "Sec. 5.4 E3", "The cross-family judge gives ${}$ [{}, {}], and dollar budgets ${}$ and ${}$",
        [(V5["delta_vs_UNIFORM"], sint), (V5["delta_vs_UNIFORM_ci"][0], dint), (V5["delta_vs_UNIFORM_ci"][1], dint),
         (usd[V["v4"]]["3"]["INDEX_r"]["delta_yield"], sint), (usd[V["v5"]]["3"]["INDEX_r"]["delta_yield"], sint)],
        "results_v2/T16 v5 INDEX_r (4,000 resamples); results_e11FI/e3.json usd_budget")
    add(A, "A.8 allocation", "the index gains ${}$ and ${}$ for the two judges and the difficulty-adaptive policy loses {} and {}",
        [(usd[V["v4"]]["3"]["INDEX_r"]["delta_yield"], sint), (usd[V["v5"]]["3"]["INDEX_r"]["delta_yield"], sint),
         (-usd[V["v4"]]["3"]["ADAPTIVE"]["delta_yield"], dint), (-usd[V["v5"]]["3"]["ADAPTIVE"]["delta_yield"], dint)],
        "results_e11FI/e3.json usd_budget")
    add(T, "Sec. 5.4", "Of the {w} tasks a budget-limited team abandons first, {w} are solved rarely or never",
        [(rv["abandoned_first"]["n"], word), (ab["B1"], word)], "results/e9_review_e11.json summary.abandoned_first")

    # ---------------------------------------------------------------- 5.5, 5.6, conclusion
    s_, x_, d_ = e6[V["v4"]], e6[V["v5"]], e6["same_minus_cross"]
    add(T, "Sec. 5.5", "difficulty $1-\\hat p$ at ${}$ [${}$, ${}$] and the cross-family judge's at ${}$ [${}$, ${}$]",
        [(s_["corr_alpha_vs_hardness"], f2), (s_["corr_ci"][0], f2), (s_["corr_ci"][1], f2),
         (x_["corr_alpha_vs_hardness"], f2), (x_["corr_ci"][0], f2), (x_["corr_ci"][1], f2)], "results_e11F/e6.json")
    add(T, "Sec. 5.5", "Their difference, ${}$ [${}$, ${}$], is indistinguishable from zero, as is the difference in attempt-pooled precision, ${}$ [${}$, ${}$], at mean false-accept rates of {} and {} and sensitivities of {} and {}",
        [(d_["corr"], f2), (d_["corr_ci"][0], f2), (d_["corr_ci"][1], f2), (d_["precision"], f3), (d_["precision_ci"][0], f3),
         (d_["precision_ci"][1], f3), (s_["mean_alpha"], f2), (x_["mean_alpha"], f2), (e2F[V["v4"]]["eta"], f2), (e2F[V["v5"]]["eta"], f2)],
        "results_e11F/e6.json same_minus_cross; results_e11F/e2.json eta")
    add(T, "Sec. 5.5", "does (${}$ [${}$, ${}$])",
        [(len_all["leniency"], s3), (len_all["ci"][0], f3), (len_all["ci"][1], f3)], "results/e11.json family_own_leniency_F.all.wrong_alpha")
    add(T, "Sec. 5.5", "null on the {} tasks without a figure", [(e6nf["tasks"], dint)], "results_e11F/e6nf.json tasks")
    add(T, "Sec. 5.6", "replay ($p<{}$)", [(math.ceil(5 * 2 / n_boot_e3 * 100) / 100, f2)],
        "results_e11FI/holm.json v4 E3 p_holm = 0; sign-p step 2/300, Holm bound 5 x 2/300")
    add(T, "Sec. 5.6", "regressivity test ($p<10^{-{}}$)", [(-math.ceil(math.log10(5 * 2 / n_boot) - 1e-12), dint)],
        "results_e11FI/holm.json v4 E4b p_holm = 0; sign-p step 2/10000, Holm bound 1e-3")
    add(T, "Sec. 5.6", "(adjusted $p\\ge{}$)",
        [(min(v[t]["p_holm"] for h in (hFI, hF) for k, v in h.items() if k != "note" for t in ("E4c", "E6")), f2)],
        "results_e11FI/holm.json, results_e11F/holm.json min p_holm over E4c, E6")
    add(T, "Sec. 5.6", "the regimes coincide ($p<{}$, Bonferroni over its four bootstrap tests)", [(5 * 4 * 2 / n_boot, f3)],
        "results_e11FI/holm.json v4|E8_any_difference p_holm = 0; sign-p step 2/10000, bound 5 x 4 x 2/10000 (results_v2/T15)")
    add(T, "Sec. 5.6", "(Holm-adjusted $p={}$; unadjusted {})", [(hFI[V["v4"]]["E8"]["p_holm"], f2), (e8["diff_yield_p"], f2)],
        "results_e11FI/holm.json v4 E8 p_holm; results_e11FI/e8.json v4 diff_yield_p")
    add(T, "Sec. 7", r"accepted {}--{}\% of benchmark-wrong attempts", [(min(ja), pct), (max(fa), pct)],
        "results_e11FI/e2.json alpha")
    add(T, "Sec. 4", r"At $N={}$ the per-pair solve-rate estimate $\hat p$ has a standard error up to {}",
        [(E["manifest"]["attempts_per_pair"], dint), (math.sqrt(0.25 / E["manifest"]["attempts_per_pair"]), f2)],
        "derived: sqrt(p(1-p)/N) at p = 0.5, N from results/e1_manifest.json")
    add(T, "Sec. 4", "on planted logs ({} checks pass)", [(E["harness_pass"], dint)],
        "evidence/harness_bigred2.log (production assay_metrics.py harness, 22 Sep; [PASS] count, 0 [FAIL])")
    add(T, "Sec. 5.3", "${}$ [${}$, ${}$] against ${}$ predicted for the same-family judge",
        [(b4["slope_measured"], f2), (b4["slope_measured_ci"][0], f2), (b4["slope_measured_ci"][1], f2), (b4["slope_predicted"], f2)],
        "results_e11FI/e4b.json v4")
    add(T, "Sec. 8", "fully clean only on the {} tasks without a figure", [(E["n_tasks"] - len(fig), dint)], "results/attempts.jsonl figure_task")
    add(T, "Sec. 8", "On the {} figure tasks they are GPT-4o judgments", [(len(fig), dint)], "results/attempts.jsonl figure_task")
    add(T, "Sec. 8", "and {w} tasks have a reference solution that fails", [(len(E["manifest"]["goldcheck"]["reference_fails"]), word)],
        "results/e1_manifest.json goldcheck.reference_fails")
    add(A, "A.7 map", "Condition F; repeated on the {} non-figure tasks", [(e6nf["tasks"], dint)], "results_e11F/e6nf.json")
    add(A, "A.7 map", "{} accepted-but-wrong artifacts and {} abandoned tasks",
        [(rv["accepted_wrong"]["n"], dint), (rv["abandoned_first"]["n"], dint)], "results/e9_review_e11.json")
    add(A, "A.7 map", "Cap sweep $K={},{},{}$; judge at threshold {}",
        [(3, dint), (5, dint), (10, dint), (nc["threshold"], dint)], "results_e11FI/e5.json cap_sweep keys, negative_control")
    add(A, "A.8 heading", "The family comparison on the {} non-figure tasks", [(e6nf["tasks"], dint)], "results_e11F/e6nf.json")
    add(A, "A.6 item 7", "same-family judge at a score threshold of {}", [(nc["threshold"], dint)], "results_e11FI/e5.json negative_control")
    add(A, "A.6 item 6", "clustered by source publication ({})", [(44, dint)],
        "experiment_plan.txt line 280 ('each of 44 papers'): a plan fact, not a log value")
    add(A, "A.8 judge input", r"figures became ${}\times{}$ gray block averages", [(32, dint), (32, dint)],
        "code/assay_sab_adapter.py line 76 (E1 signature script: reshape(32, bh, 32, bw).mean)")

    # ---------------------------------------------------------------- appendix
    add(A, "A.6 item 4", "stopped at {} of {} calls", [(E["e10_n"], kint), (E["e10_man"]["n_jobs"], kint)],
        "results/e10_rejudge.jsonl lines; results/e10_rejudge_manifest.json n_jobs")
    add(A, "A.6 item 6", "the source repository ({})", [(E["tasks"]["repositories"], dint)], "data/task_to_publication_meta.json")
    add(A, "A.6 item 7", r"The planned control, $v_2$, accepts {}\% of wrong attempts", [(al["v2"], pct)], "results_e11FI/e2.json v2.alpha")
    add(A, "A.6 item 7", "where its false-accept rate is {}", [(nc["alpha"], f3)], "results_e11FI/e5.json negative_control.v4[90]")
    add(A, "A.7 map", r"{} agents $\times$ {} tasks $\times$ {} unconditional attempts, temperature {}",
        [(E["n_agents"], dint), (E["n_tasks"], dint), (E["manifest"]["attempts_per_pair"], dint), (E["temperature"], lambda x: f"{x:g}")],
        "results/e1_manifest.json")
    add(A, "A.8 timing", "The logging pass took {} hours of wall clock for the slowest of {w} shards",
        [(E["timing"]["slowest_shard_hours"], lambda x: f"{x:.1f}"), (E["timing"]["n_shards"], word)],
        "Big Red sacct job 8307440 (Elapsed of the slowest array task)")
    add(A, "A.8 v6", r"every correct attempt and {}\% of wrong ones", [(al["v2"], pct)], "results_e11FI/e2.json v2")
    add(A, "A.8 non-figure", "the family difference is ${}$ [${}$, ${}$] in the correlation of false accepts with difficulty, ${}$ [${}$, ${}$] in attempt-pooled precision, and ${}$ [${}$, ${}$] in own-family leniency",
        [(e6nf["same_minus_cross"]["corr"], s2), (e6nf["same_minus_cross"]["corr_ci"][0], f2), (e6nf["same_minus_cross"]["corr_ci"][1], f2),
         (e6nf["same_minus_cross"]["precision"], s3), (e6nf["same_minus_cross"]["precision_ci"][0], f3), (e6nf["same_minus_cross"]["precision_ci"][1], f3),
         (len_nf["leniency"], s3), (len_nf["ci"][0], f3), (len_nf["ci"][1], f3)],
        "results_e11F/e6nf.json; results/e11.json family_own_leniency_F.nonfigure")
    slabs = {"Pooled (primary)": t4["pooled"], "$v_1$ executes": t4["per_check"][V["v1"]], "$v_2$ schema valid": t4["per_check"][V["v2"]],
             "$v_4$ same-family judge": t4["per_check"][V["v4"]], "$v_5$ cross-family judge": t4["per_check"][V["v5"]],
             r"$v_6$ $v_2\vee v_5$": t4["per_check"][V["v6"]], "same-attempt stratifier": t4["same_attempt_stratifier"],
             "persistence limit $K{=}3$": t4["cap_3"]}
    for lab, r in slabs.items():
        add(A, "A.8 slopes", f"{lab} & {{}} & [{{}}, {{}}]",
            [(r["ols_slope"], f2), (r["ols_slope_null_ci"][0], f2), (r["ols_slope_null_ci"][1], f2)], f"results_e11FI/e4table.json {lab}")
    add(A, "A.8 qualitative", "Of the {w} accepted-but-wrong artifacts, {w} are figures: in {w} the error is plain",
        [(rv["accepted_wrong"]["n"], word), (n_fig, word), (cat["A3-seen"], word)], "results/e9_review_e11.json")
    add(A, "A.8 qualitative", "in {w} it shows only beside the reference, and {w} were accepted by the text-only judge. Of the other {w}, {w} break an output contract the instruction never states, {w} depart visibly from the instruction, {w} are correct work the benchmark grades wrong, and {w} has plausible output",
        [(cat["A3-subtle"], word), (cat["A3-unseen"], word), (rv["accepted_wrong"]["n"] - n_fig, word), (cat["A4"], word), (cat["A2"], word),
         (cat["A6"], word), (cat["A1"], word)], "results/e9_review_e11.json summary.accepted_wrong.categories")
    add(A, "A.8 qualitative", "Of the {w} tasks a budget-limited team abandons first, {w} are solved rarely or never ({w} never), so abandoning them is right; in {w} the judge sees correct work and scores it low; in {w} the gold label itself is doubtful",
        [(rv["abandoned_first"]["n"], word), (ab["B1"], word), (E["never_solved"], word), (ab["B2"], word), (ab["B4"], word)],
        "results/e9_review_e11.json summary.abandoned_first; abandoned_first[*].p_by_agent")

    # ---------------------------------------------------------------- qualitative claims
    cl = []
    claim = lambda loc, text, ok, src: cl.append({"loc": loc, "claim": text, "pass": bool(ok), "src": src})
    claim("Table 1 caption; Sec. 5.2", "every margin excludes zero", all(e2[v]["margin_ci"][0] > 0 for v in V.values()), "results_e11FI/e2.json margin_ci")
    claim("Table 1 notes", "eta-hat = 1.00 for v1 and v2", e2[V["v1"]]["eta"] == 1 and e2[V["v2"]]["eta"] == 1, "results_e11FI/e2.json")
    claim("Sec. 5.2", "judges' eta equal at 2 dp (0.83 both)", f2(e2[V["v4"]]["eta"]) == f2(e2[V["v5"]]["eta"]), "results_e11FI/e2.json")
    claim("Sec. 5.2", "free checks transfer across disciplines in every case",
          all(t["eta_transfers"] and t["alpha_transfers"] for v in (V["v1"], V["v2"], V["v6"]) for t in e2[v]["transfer_by_domain"].values()),
          "results_e11FI/e2.json transfer_by_domain")
    claim("Sec. 5.2; Abstract", "all four scaffold intervals (wrong attempts) above zero", all(x["ci"][0] > 0 for x in wa), "results/e11.json scaffold FI")
    claim("Abstract; Sec. 5.3", "revised test detects no order dependence (pooled inside permutation null)", e4["consistent_with_null"], "results_e11FI/e4.json")
    claim("Table 2 caption", "the revised rows (incl. split halves) lie inside their permutation nulls",
          all(r["consistent_with_null"] for r in [t4["pooled"], t4["same_attempt_stratifier"], t4["cap_3"], hv] + list(t4["per_check"].values())),
          "results_e11FI/e4table.json")
    claim("Table 2 caption; Sec. 5.3", "the planned test (halves, pooled plug-in rates, parametric null) rejects",
          not pre["consistent_with_null"], "results_e11FI/e4.json as_preregistered")
    claim("Table 2 notes", "the planned test's output stores no observed bootstrap CI", "paired_diff_ci" not in pre and "ci" not in pre,
          "results_e11FI/e4.json as_preregistered keys")
    claim("Sec. 5.3 (as printed)", "the value printed for the planned test is not the split-half variant's (-0.067)",
          E["planned_value_printed"] in (None, f3(pre["paired_diff"])), f"first number after 'planned' test text: {E['planned_value_printed']}")
    claim("Sec. 5.3 (as printed)", "the bracket after the 89-task estimate is labeled as a null (robust89 stores only a null interval)",
          E["r89_labeled_null"], "results_e11FI/robust89.json e4 has paired_diff and null_ci only; Sec. 5.1 says every interval is a bootstrap CI")
    claim("Sec. 5.1", "the number of departures the main text says Appendix A.6 lists equals the items in A.6",
          E["a6_word"] is not None and E["a6_word"].lower() == WORDS.get(E["a6_items"]),
          f"main text says '{E['a6_word']}'; assay_appendix.tex A.6 enumerate has {E['a6_items']} items")
    claim("A.8 qualitative", "a histogram counts the test file's -999 placeholders as data (reviewed artifact)",
          "-999 placeholders" in json.dumps(E["review"]), "results/e9_review_e11.json evidence text")
    claim("Sec. 5.3", "inside its null for every check, both robustness variants, any check left out, any agent left out, without the 13 tasks",
          all(r["consistent_with_null"] for r in t4["leave_one_check_out"].values()) and e4["verdict_stable_across_agents"]
          and all(x["consistent_with_null"] for x in e4["leave_one_agent_out"].values()) and r89["e4"]["consistent"],
          "results_e11FI/e4table.json, e4.json, robust89.json")
    claim("Sec. 5.3", "forfeiture regressive for all five checks", all(b[v]["regressive_measured"] for v in V.values()), "results_e11FI/e4b.json")
    claim("Sec. 5.1", "tests of Sec. 5.3 reach the same verdicts under all three judge inputs (E1 summary, F, FI)",
          all(R(d, "e4")["consistent_with_null"] and all(R(d, "e4b")[v]["regressive_measured"] for v in V.values())
              and all(x["flat"] and x["yield_consistent"] for k, x in R(d, "e4c").items() if k.startswith("v"))
              and all(R(d, "e5")["cap_sweep"][k]["consistent"] for k in ("3", "5", "10"))
              for d in ("results", "results_e11F", "results_e11FI")), "results*/e4, e4b, e4c, e5")
    claim("Sec. 5.3", "cap sweep inside its null at K = 3, 5, 10", all(cs[k]["consistent"] for k in cs), "results_e11FI/e5.json")
    claim("Sec. 5.3", "placebo: 200 shuffles, every check's mean within-task margin within +-0.002",
          all(x["shuffles"] == 200 and abs(x["within_margin_mean"]) <= 0.002 for x in pl.values()), "results_e11FI/e5.json")
    claim("Sec. 5.3", "P2 consistent for the same-family judge (yield rate inside permutation interval)", c["yield_consistent"], "results_e11FI/e4c.json")
    claim("Sec. 5.4", "selection does not beat stop-and-ship on both yield and precision (v4)",
          not (e8["diff_yield_ci"][0] > 0 and e8["diff_precision_ci"][0] > 0) and not (e8["diff_yield_thresholded_ci"][0] > 0 and e8["diff_precision_thresholded_ci"][0] > 0),
          "results_e11FI/e8.json v4")
    claim("Sec. 5.4", "cross-family judge gives the same E8 pattern (always-ship: yield n.s., precision lower; thresholded: precision n.s., yield lower)",
          e8v5["diff_yield_ci"][0] < 0 < e8v5["diff_yield_ci"][1] and e8v5["diff_precision_ci"][1] < 0
          and e8v5["diff_precision_thresholded_ci"][0] < 0 < e8v5["diff_precision_thresholded_ci"][1] and e8v5["diff_yield_thresholded_ci"][1] < 0,
          "results_e11FI/e8.json v5")
    claim("Table 3 notes", "ranking by r-hat gives the same result as q-hat", p3["INDEX_q"] == {**p3["INDEX_r"]}, "results_e11FI/e3.json")
    claim("Sec. 5.5", "family difference, precision difference and own-family leniency all null (CI covers 0), F",
          d_["corr_ci"][0] < 0 < d_["corr_ci"][1] and d_["precision_ci"][0] < 0 < d_["precision_ci"][1] and len_all["ci"][0] < 0 < len_all["ci"][1],
          "results_e11F/e6.json; results/e11.json")
    claim("Sec. 5.5", "all three comparisons null on the 38 non-figure tasks",
          all(e6nf["same_minus_cross"][k][0] < 0 < e6nf["same_minus_cross"][k][1] for k in ("corr_ci", "precision_ci")) and len_nf["ci"][0] < 0 < len_nf["ci"][1],
          "results_e11F/e6nf.json; results/e11.json")
    claim("Sec. 5.5", "both judges' false accepts gather on tasks the solver does well (both correlations below zero)",
          s_["corr_ci"][1] < 0 and x_["corr_ci"][1] < 0, "results_e11F/e6.json")
    claim("Sec. 5.6", "Holm (v4): E4b and E3 reject; E4c and E6 do not; E8 yield-only does not; E8 any-difference rejects",
          hFI[V["v4"]]["E4b"]["reject_at_05"] and hFI[V["v4"]]["E3"]["reject_at_05"] and not hFI[V["v4"]]["E4c"]["reject_at_05"]
          and not hFI[V["v4"]]["E6"]["reject_at_05"] and not hFI[V["v4"]]["E8"]["reject_at_05"] and hFI[V["v4"] + "|E8_any_difference"]["E8"]["reject_at_05"],
          "results_e11FI/holm.json")
    claim("Sec. 5.6", "cross-family judge gives the same Holm decisions",
          all(hFI[V["v5"] + s][t]["reject_at_05"] == hFI[V["v4"] + s][t]["reject_at_05"] for s in ("", "|E8_any_difference") for t in hFI[V["v4"]]),
          "results_e11FI/holm.json")
    claim("A.8 qualitative", "no abandoned task is abandoned because the judge could not see the evidence (B3 = 0)",
          ab.get("B3", 0) == 0 and rv["abandoned_first"]["rejected_mainly_for_visibility"] == 0, "results/e9_review_e11.json")
    _extra(R, E, add, claim, V)
    return ent, cl



def _extra(R, E, add, claim, V):
    """Statements added in the Version 2 revision of 27 Sep (red flags C3, C4, M2-M8,
    m1-m5 answered from the free analyses). Sources: regenerated stage outputs and
    results_v2/T*/result.json (each validated against production before use)."""
    T, A = "main", "appendix"
    FI = lambda s: R("results_e11FI", s)
    T12, T13, T14, T15, T16, T17 = (E["v2"](t) for t in ("T12", "T13", "T14", "T15", "T16", "T17"))
    e11 = R("results", "e11")["scaffold_within_judge_model"]["FI"]
    cells = (("DeepSeek / DeepSeek", "deepseek-v4-pro-0813", "DeepSeek", "judge=DeepSeek|solver=DeepSeek"),
             ("DeepSeek / Claude", "deepseek-v4-pro-0813", "Anthropic", "judge=DeepSeek|solver=Claude"),
             ("Claude / Claude", "claude-sonnet-5", "Anthropic", "judge=Claude|solver=Claude"),
             ("Claude / DeepSeek", "claude-sonnet-5", "DeepSeek", "judge=Claude|solver=DeepSeek"))
    # ---- main text
    add(T, "Sec. 5.1", "Each judge returns a score from {} to {} at temperature {} and accepts at {} or above",
        [(0, dint), (100, dint), (E["judge_temperature"], lambda x: f"{x:g}"), (E["manifest"]["judge_accept_threshold"], dint)],
        "configs/judge_prompt.txt (0-100 score); code/assay_rejudge_full.py temperature; results/e1_manifest.json judge_accept_threshold")
    for lab, m, fam, _ in cells:
        wa, ce = e11[m][fam]["wrong_alpha"], e11[m][fam]["correct_eta"]
        add(T, "Table 1 B", f"{lab}}} & ${{}}$ & ${{}}$ & [{{}}, {{}}]",
            [(ce["self_debug_minus_direct"], s2), (wa["self_debug_minus_direct"], s2), (wa["ci"][0], f2), (wa["ci"][1], f2)],
            f"results/e11.json scaffold_within_judge_model.FI.{m}.{fam}")
    pa = T12["panelA_all"]
    add(T, "Table 1 notes", r"95\% CIs of $\hat\alpha$ for $v_1,v_2,v_4,v_5,v_6$: [{}, {}], [{}, {}], [{}, {}], [{}, {}], [{}, {}]; of the judges' $\hat\eta$: [{}, {}]",
        [x for v in V.values() for x in ((pa[v]["alpha_ci"][0], f2), (pa[v]["alpha_ci"][1], f2))]
        + [(pa[V["v4"]]["eta_ci"][0], f2), (pa[V["v4"]]["eta_ci"][1], f2)], "results_v2/T12 panelA_all alpha_ci, eta_ci")
    claim("Table 1 notes", "both judges' eta CI round to the same interval",
          [f2(x) for x in pa[V["v4"]]["eta_ci"]] == [f2(x) for x in pa[V["v5"]]["eta_ci"]], "results_v2/T12 panelA_all")
    comp = T13["composition"]
    rda = [T13["restricted_delta_alpha"][c]["v2_pass"]["estimate"] for *_, c in cells]
    add(T, "Sec. 5.2", "output ({} to {} for DeepSeek, {} to {} for Claude), and among those the judges accept its work no more often ($\\Delta\\hat\\alpha$ from ${}$ to ${}$)",
        [(comp["solver=DeepSeek"]["v2_schema"]["weighted_level_direct"], f2), (comp["solver=DeepSeek"]["v2_schema"]["weighted_level_debug"], f2),
         (comp["solver=Claude"]["v2_schema"]["weighted_level_direct"], f2), (comp["solver=Claude"]["v2_schema"]["weighted_level_debug"], f2),
         (min(rda), f2), (max(rda), s2)], "results_v2/T13 composition.v2_schema; restricted_delta_alpha (v2-pass)")
    claim("Sec. 5.2", "the scaffold effect vanishes among v2-pass wrong attempts (no restricted CI above 0)",
          T13["decision_gate"]["verdict"].upper().startswith("VANISH"), "results_v2/T13 decision_gate")
    add(T, "Sec. 5.2", "The pattern holds on the {} tasks whose gold labels are executable checks", [(38, dint)],
        "results_v2/T12 gate (non-figure subset)")
    claim("Sec. 5.2; A.8", "the pattern holds on the 38 non-figure tasks", T12["gate"]["nonfigure"]["holds"], "results_v2/T12 gate")
    add(T, "Sec. 5.2", "drawn by a fixed seed, {w} per judge, one per task", [(E["cfg"]["analysis"]["e9"]["accepted_wrong_per_judge"], word)],
        "configs/default.yaml analysis.e9; results_v2/T17 m5")
    m8 = T17["M8"]["e4_408_all_pairs"]
    add(T, "Table 2 notes", "(four lack one judge score; all {} give ${}$ [${}$, {}])",
        [(m8["n_pairs"], dint), (m8["paired_diff"], s3), (m8["paired_diff_ci"][0], f3), (m8["paired_diff_ci"][1], f3)],
        "results_v2/T17 M8.e4_408_all_pairs")
    claim("Table 2 notes", "exactly four pairs lack a judge score in the FI log", len(T17["M8"]["undefined_attempts_in_FI_log"]) == 4,
          "results_v2/T17 M8")
    m5 = T14["M5_pooled"]["K10"]
    add(T, "Sec. 5.3", "Pooled at $K={}$, the same-family judge forfeits {} [{}, {}] of the effort",
        [(10, dint), (m5[V["v4"]]["measured"], f2), (m5[V["v4"]]["measured_ci"][0], f2), (m5[V["v4"]]["measured_ci"][1], f2)],
        "results_v2/T14 M5_pooled.K10")
    claim("Sec. 5.3", "pooled forfeiture equals its prediction for every check (measured - predicted CI covers 0)",
          all(d["measured_minus_predicted_ci"][0] <= 0 <= d["measured_minus_predicted_ci"][1] for d in m5.values()), "results_v2/T14 M5_pooled.K10")
    lo = T14["M3_loao_x"][V["v4"]]["loao_key"]
    add(T, "Sec. 5.3", "(${}$ against ${}$ for the same-family judge when difficulty is measured on the other agents)",
        [(lo["measured"]["slope"], f2), (lo["predicted"]["slope"], f2)], "results_v2/T14 M3_loao_x v4")
    st = T14["strata_ci"][V["v4"]]
    add(T, "Sec. 5.3", "hardest fifth of pairs forfeits {} [{}, {}] of its attempts and the easiest fifth {} [{}, {}]",
        [(st[0]["measured"], f2), (st[0]["measured_ci_fixed"][0], f2), (st[0]["measured_ci_fixed"][1], f2),
         (st[-1]["measured"], f2), (st[-1]["measured_ci_fixed"][0], f2), (st[-1]["measured_ci_fixed"][1], f2)], "results_v2/T14 strata_ci v4 (fixed membership)")
    add(T, "Sec. 5.4 E8", "caps of {}, {} and {} attempts give the same pattern", [(2, dint), (3, dint), (5, dint)], "results_v2/T15 p3b")
    claim("Sec. 5.4", "E8 claim holds at caps 2, 3, 5 and 10 for both judges",
          all(T15["p3b"][k][v]["verdict"]["claim_holds"] for k in ("2", "3", "5", "10") for v in (V["v4"], V["v5"])), "results_v2/T15 p3b")
    add(T, "Sec. 5.5", "not significantly without the {} reference-fail tasks", [(13, dint)], "results/e1_manifest.json goldcheck")
    row = {r["quantity"]: r for r in T17["P3e_table"]}
    cross89 = next(r for q, r in row.items() if q.startswith("E6 (F log) corr") and "cross" in q)["tasks_89"]
    same89 = next(r for q, r in row.items() if q.startswith("E6 (F log) corr") and "same" in q and "cross" not in q)["tasks_89"]
    claim("Sec. 5.5; Sec. 8; A.8", "without the 13 tasks the cross-family correlation CI covers 0 and the same-family one does not",
          cross89[1][0] <= 0 <= cross89[1][1] and same89[1][1] < 0, "results_v2/T17 P3e_table")
    claim("Sec. 8; A.8", "no other conclusion changes without the 13 tasks",
          [r["quantity"] for r in T17["P3e_table"] if r.get("conclusion_changes")] in ([], [q for q in row if q.startswith("E6 (F log) corr") and "cross" in q]),
          "results_v2/T17 P3e_table conclusion_changes")
    runs = T15["p3d"]["runs"]
    claim("Sec. 5.5", "the family difference stays null at matched mean false-accept rates (both matchings)",
          all(runs[k]["stage_e6"]["same_minus_cross"]["corr_ci"][0] <= 0 <= runs[k]["stage_e6"]["same_minus_cross"]["corr_ci"][1]
              for k in ("match_v4_threshold", "match_v5_threshold")), "results_v2/T15 p3d")
    claim("Sec. 5.1", "the logging pass graded figures with GPT-4o-2024-05-13", E["manifest"]["figure_grader"] == "openai/gpt-4o-2024-05-13",
          "results/e1_manifest.json figure_grader")
    # ---- appendix A.8
    rj = E["e11_calls"]
    add(A, "A.8 re-judging", "both judges on every attempt under F ({}), Claude on the {} attempts with images under FI, and a {}-attempt re-test per judge ({})",
        [(rj["F"], kint), (rj["FI"], kint), (rj["retest_per_judge"], dint), (rj["retest"], dint)], "results/e11_rejudge.jsonl by condition")
    add(A, "A.8 re-judging", "temperature {}; {w} FI calls and {w} F call returned no score",
        [(E["judge_temperature"], lambda x: f"{x:g}"), (rj["undef_FI"], word), (rj["undef_F"], word)], "results/e11_rejudge.jsonl accept null")
    e2 = FI("e2")
    add(A, "A.8 v6", "token mean ({}) also covers the {w} attempts on which $v_5$ returned no score, which $v_5$'s mean ({}) excludes",
        [(e2[V["v6"]]["check_tokens_per_attempt"], kint), (3, word), (e2[V["v5"]]["check_tokens_per_attempt"], kint)], "results_e11FI/e2.json check_tokens_per_attempt")
    lab = {"v1": "$v_1$", "v2": "$v_2$", "v4": "$v_4$", "v5": "$v_5$", "v6": "$v_6$"}
    for k, v in V.items():
        n, g = T12["panelA_nonfigure"][v], T12["panelA_figure"][v]
        add(A, "A.8 non-figure table", f"{lab[k]} & {{}} [{{}}, {{}}] & {{}} [{{}}, {{}}] & {{}} [{{}}, {{}}] & {{}} [{{}}, {{}}]",
            [(n["alpha"], f2), (n["alpha_ci"][0], f2), (n["alpha_ci"][1], f2), (n["margin"], f2), (n["margin_ci"][0], f2), (n["margin_ci"][1], f2),
             (g["alpha"], f2), (g["alpha_ci"][0], f2), (g["alpha_ci"][1], f2), (g["margin"], f2), (g["margin_ci"][0], f2), (g["margin_ci"][1], f2)],
            f"results_v2/T12 panelA_nonfigure/figure {v}")
    add(A, "A.8 non-figure", "($\\hat\\eta$ {} and {})", [(T12["panelA_nonfigure"][V["v4"]]["eta"], f2), (T12["panelA_nonfigure"][V["v5"]]["eta"], f2)],
        "results_v2/T12 panelA_nonfigure eta")
    pbn = T12["panelB_nonfigure"]
    add(A, "A.8 non-figure", "non-figure tasks are ${}$ [{}, {}], ${}$ [{}, {}], ${}$ [{}, {}] and ${}$ [{}, {}]",
        [x for _, m, fam, _ in cells for x in ((pbn[m][fam]["wrong_alpha"]["self_debug_minus_direct"], s2),
         (pbn[m][fam]["wrong_alpha"]["ci"][0], lambda v: f"{v:.3f}" if abs(v) < 0.01 else f"{v:.2f}"), (pbn[m][fam]["wrong_alpha"]["ci"][1], f2))],
        "results_v2/T12 panelB_nonfigure")
    cd, cc = comp["solver=DeepSeek"]["v2_schema"], comp["solver=Claude"]["v2_schema"]
    add(A, "A.8 scaffold", "required output from {} to {} (DeepSeek; ${}$ [{}, {}]) and from {} to {} (Claude; ${}$ [{}, {}])",
        [(cd["weighted_level_direct"], f2), (cd["weighted_level_debug"], f2), (cd["estimate"], s2), (cd["ci"][0], f2), (cd["ci"][1], f2),
         (cc["weighted_level_direct"], f2), (cc["weighted_level_debug"], f2), (cc["estimate"], s2), (cc["ci"][0], f2), (cc["ci"][1], f2)],
        "results_v2/T13 composition.v2_schema")
    rr = [T13["restricted_delta_alpha"][c]["v2_pass"] for *_, c in cells]
    add(A, "A.8 scaffold", "Table~1B are ${}$ [${}$, {}], ${}$ [${}$, ${}$], ${}$ [${}$, {}] and ${}$ [${}$, {}]",
        [x for d in rr for x in ((d["estimate"], s2), (d["ci"][0], f2), (d["ci"][1], f2))], "results_v2/T13 restricted_delta_alpha.v2_pass")
    ts = T14["tie_sensitivity"]; s1 = ts["per_check"][V["v4"]]["s1"]
    add(A, "A.8 strata", "{} of the {} pairs have a key of zero", [(ts["n_key_eq_0"], dint), (404, dint)], "results_v2/T14 tie_sensitivity")
    add(A, "A.8 strata", "hardest-fifth forfeiture averages {} (range {}--{}) instead of {}",
        [(s1["mean"], f2), (s1["min"], f2), (s1["max"], f2), (T14["strata_ci"][V["v4"]][0]["measured"], f2)], "results_v2/T14 tie_sensitivity v4 s1")
    L = T14["M3_loao_x"]
    add(A, "A.8 strata", "gives slopes of ${}$ [${}$, ${}$] against ${}$ predicted (same-family judge), ${}$ against ${}$ (cross-family) and ${}$ against ${}$ ($v_1$)",
        [(L[V["v4"]]["loao_key"]["measured"]["slope"], f2), (L[V["v4"]]["loao_key"]["measured"]["ci_recut"][0], f2),
         (L[V["v4"]]["loao_key"]["measured"]["ci_recut"][1], f2), (L[V["v4"]]["loao_key"]["predicted"]["slope"], f2),
         (L[V["v5"]]["loao_key"]["measured"]["slope"], f2), (L[V["v5"]]["loao_key"]["predicted"]["slope"], f2),
         (L[V["v1"]]["loao_key"]["measured"]["slope"], f2), (L[V["v1"]]["loao_key"]["predicted"]["slope"], f2)], "results_v2/T14 M3_loao_x")
    add(A, "A.8 strata", "measured forfeiture is {} [{}, {}] for the same-family judge, {} [{}, {}] for the cross-family judge and {} [{}, {}] for $v_1$, each within {} of its prediction",
        [x for v in (V["v4"], V["v5"], V["v1"]) for x in ((m5[v]["measured"], f2), (m5[v]["measured_ci"][0], f2), (m5[v]["measured_ci"][1], f2))]
        + [(math.ceil(max(abs(m5[v]["measured"] - m5[v]["predicted"]) for v in (V["v4"], V["v5"], V["v1"])) * 1000) / 1000, f3)],
        "results_v2/T14 M5_pooled.K10")
    P16 = T16["tables"]["PROD_logged_order"][V["v4"]]
    for lab_, pol in ((r"\textsc{Uniform}", "UNIFORM"), ("Adaptive", "ADAPTIVE"), ("Rotation", "FEWEST"), (r"\textsc{Index}", "INDEX_q"),
                      ("Online index", "ONLINE_PM"), (r"\textsc{Oracle}", "ORACLE_r")):
        add(A, "A.8 allocation table", f"{lab_} & {{}} & {{}} & {{}} & {{}} \\\\",
            [(P16[b][pol]["yield"], dint) for b in ("1", "2", "3", "5")], f"results_v2/T16 PROD_logged_order v4 {pol}")
    ctx = "".join(" & ${}$ " + ("[${}$, {}]" if P16[b]["INDEX_q"]["delta_vs_UNIFORM_ci"][0] < 0 else "[{}, {}]") for b in ("1", "2", "3", "5"))
    add(A, "A.8 allocation table", ctx.strip(),
        [x for b in ("1", "2", "3", "5") for x in ((P16[b]["INDEX_q"]["delta_vs_UNIFORM"], sint), (P16[b]["INDEX_q"]["delta_vs_UNIFORM_ci"][0], dint),
                                                   (P16[b]["INDEX_q"]["delta_vs_UNIFORM_ci"][1], dint))], "results_v2/T16 INDEX_q vs UNIFORM per budget")
    OA = T16["tables"]["ORDER_averaged"][V["v4"]]["prod"]["3"]
    add(A, "A.8 allocation", "orders, \\textsc{Index} gains ${}$ (order SD {}) and rotation ${}$",
        [(OA["INDEX_q"]["mean_delta_vs_UNIFORM"], lambda x: f"{x:+.1f}"), (OA["INDEX_q"]["sd_delta_vs_UNIFORM"], lambda x: f"{x:.1f}"),
         (OA["FEWEST"]["mean_delta_vs_UNIFORM"], lambda x: f"{x:+.1f}")], "results_v2/T16 ORDER_averaged v4 B=3")
    DJ = T16["tables"]["DISJ"][V["v4"]]
    add(A, "A.8 allocation", "last five gains ${}$ [{}, {}] at one attempt per pair, ${}$ [{}, {}] at two and ${}$ [{}, {}] at three",
        [x for b in ("1", "2", "3") for x in ((DJ[b]["INDEX_own"]["delta_vs_UNIFORM"], lambda v: f"{v:+.1f}"),
                                              (DJ[b]["INDEX_own"]["delta_vs_UNIFORM_ci"][0], lambda v: f"{v:.1f}"),
                                              (DJ[b]["INDEX_own"]["delta_vs_UNIFORM_ci"][1], lambda v: f"{v:.1f}"))], "results_v2/T16 DISJ INDEX_own")
    PO = T16["tables"]["POOL"][V["v4"]]["3"]
    add(A, "A.8 allocation", "per-agent rates give the same gain (${}$ [{}, {}])",
        [(PO["INDEX_r_agent"]["delta_vs_UNIFORM"], sint), (PO["INDEX_r_agent"]["delta_vs_UNIFORM_ci"][0], dint), (PO["INDEX_r_agent"]["delta_vs_UNIFORM_ci"][1], dint)],
        "results_v2/T16 POOL v4 B=3")
    claim("A.8 allocation", "global and per-agent rates give the same pooled yield", PO["INDEX_r_agent"]["yield"] == PO["INDEX_r_global"]["yield"], "results_v2/T16 POOL")
    k2 = T15["p3b"]["2"][V["v4"]]
    add(A, "A.8 selection", "(at a cap of {}, same-family judge: yield ${}$ [{}, {}], precision ${}$ [${}$, ${}$])",
        [(2, dint), (k2["diff_yield"]["est"], s3), (k2["diff_yield"]["ci"][0], f3), (k2["diff_yield"]["ci"][1], f3),
         (k2["diff_precision"]["est"], f3), (k2["diff_precision"]["ci"][0], f3), (k2["diff_precision"]["ci"][1], f3)], "results_v2/T15 p3b K=2 v4")
    p3c = [T15["p3c"][f"{v}|summary"] for v in (V["v4"], V["v5"])]
    add(A, "A.8 threshold", "threshold at {}, {}, {}, {} and {}, correct shipments per attempt stay within {}\\% of their order-free expectation",
        [(t, dint) for t in T15["p3c"]["thresholds"]] + [(math.ceil(max(max(abs(1 - x) for x in s["ratio_observed_over_orderfree_range"]) for s in p3c) * 1000) / 10, lambda x: f"{x:.1f}")],
        "results_v2/T15 p3c summaries")
    claim("A.8 threshold", "Lemma 3.1 consistent at every threshold, both judges", all(s["lemma_consistent_every_threshold"] for s in p3c), "results_v2/T15 p3c")
    e4_89 = row["E4 pooled paired diff [95% CI] null [95%] (intersection)"]["tasks_89"]
    add(A, "A.8 89 tasks", "the forfeiture test gives ${}$ [${}$, ${}$], null [${}$, ${}$]",
        [(e4_89[0], s3), (e4_89[1][0], f3), (e4_89[1][1], f3), (e4_89[2][0], f3), (e4_89[2][1], f3)], "results_v2/T17 P3e_table")
    v4_89 = row["Table1 v4 eta/alpha/margin [CI]"]["tasks_89"]
    add(A, "A.8 89 tasks", "the same-family judge's margin is {} [{}, {}]", [(v4_89[2], f2), (v4_89[3][0], f2), (v4_89[3][1], f2)], "results_v2/T17 P3e_table")
    sc89 = row["Scaffold (self-debug - direct) wrong-attempt accept, within judge model: range"]["tasks_89"]
    add(A, "A.8 89 tasks", "the scaffold contrasts span {}--{}", [(sc89[0], f2), (sc89[1], f2)], "results_v2/T17 P3e_table")
    b89 = row["E4b v4 measured slope [CI] / predicted"]["tasks_89"]; s89 = row["E4b v4 measured withdrawal hardest / easiest stratum"]["tasks_89"]
    add(A, "A.8 89 tasks", "the regressivity slope is ${}$ [${}$, ${}$] (predicted ${}$), with strata {} and {}",
        [(b89[0], f2), (b89[1][0], f2), (b89[1][1], f2), (b89[2], f2), (s89[0], f2), (s89[1], f2)], "results_v2/T17 P3e_table")
    add(A, "A.8 89 tasks", "correlation of false accepts with difficulty is ${}$ [${}$, ${}$], the same-family judge's ${}$ [${}$, ${}$]",
        [(cross89[0], f2), (cross89[1][0], f2), (cross89[1][1], f2), (same89[0], f2), (same89[1][0], f2), (same89[1][1], f2)], "results_v2/T17 P3e_table")
    add(A, "A.8 89 tasks", "On the remaining {} tasks ({} repositories)", [(89, dint), (T17["P3e_n"]["clusters"], dint)],
        "results_v2/T17 P3e_n")
    r1, r2 = runs["match_v4_threshold"], runs["match_v5_threshold"]
    d1, d2 = r1["stage_e6"]["same_minus_cross"], r2["stage_e6"]["same_minus_cross"]
    add(A, "A.8 matched family", "correlation null: ${}$ [${}$, ${}$] with the same-family judge's threshold at {} (false-accept rates {} and {}), and ${}$ [${}$, ${}$] with the cross-family judge's at {} ({} and {}); the difference in precision is ${}$ [${}$, ${}$] and ${}$ [${}$, ${}$]",
        [(d1["corr"], f2), (d1["corr_ci"][0], f2), (d1["corr_ci"][1], f2), (r1["t4"], dint), (r1["alpha_v4"], f3), (r1["alpha_v5"], f3),
         (d2["corr"], f2), (d2["corr_ci"][0], f2), (d2["corr_ci"][1], f2), (r2["t5"], dint), (r2["alpha_v4"], f3), (r2["alpha_v5"], f3),
         (d1["precision"], f3), (d1["precision_ci"][0], f3), (d1["precision_ci"][1], f3), (d2["precision"], f3), (d2["precision_ci"][0], f3), (d2["precision_ci"][1], f3)],
        "results_v2/T15 p3d runs")
    review = E["review"]["accepted_wrong"]
    add(A, "A.8 qualitative", "{w} accepted-but-wrong artifacts per judge", [(E["cfg"]["analysis"]["e9"]["accepted_wrong_per_judge"], word)],
        "configs/default.yaml analysis.e9.accepted_wrong_per_judge")
    add(A, "A.8 qualitative", "{w} of the twenty artifacts come from figure tasks; the {w} counted as figures",
        [(E["review"]["summary"]["accepted_wrong"]["figure_tasks"], Word), (sum(1 for x in review if str(x.get("category", "")).startswith("A3")), word)],
        "results/e9_review_e11.json summary.accepted_wrong.figure_tasks; accepted_wrong[*].category")

def run(root, paper, canon):
    R = lambda d, s: json.load(open(os.path.join(root, d, f"{s}.json")))
    rows = [json.loads(l) for l in open(os.path.join(root, "results", "attempts.jsonl"))]
    man = json.load(open(os.path.join(root, "results", "e1_manifest.json")))
    import yaml
    cfg = yaml.safe_load(open(os.path.join(root, "configs", "default.yaml")))
    pub = json.load(open(os.path.join(root, "data", "task_to_publication.json")))
    review = json.load(open(os.path.join(canon, "results", "e9_review_e11.json")))
    fig = sorted({r["task"] for r in rows if r["figure_task"]})
    timing = json.load(open(os.path.join(root, "evidence", "timing.json")))
    E = {"n_rows": len(rows), "n_agents": len({r["agent"] for r in rows}), "n_tasks": len({r["task"] for r in rows}),
         "solver_tokens": sum(float(r["cost"]["solver_tokens"]) for r in rows), "usd": sum(float(r["usd"]) for r in rows),
         "manifest": man, "temperature": {a["temperature"] for a in man["agents"]}.pop(), "cfg": cfg, "review": review,
         "tasks": {"figure": fig, "figure_attempts": sum(r["figure_task"] for r in rows),
                   "repositories": len({pub[t] for t in man["task_ids"]})},
         "e11_man": json.load(open(os.path.join(root, "results", "e11_rejudge_manifest.json"))),
         "e10_man": json.load(open(os.path.join(root, "results", "e10_rejudge_manifest.json"))),
         "e10_n": sum(1 for _ in open(os.path.join(root, "results", "e10_rejudge.jsonl"))),
         "never_solved": sum(1 for x in review["abandoned_first"] if x["category"] == "B1" and max(x["p_by_agent"].values()) == 0),
         "timing": timing}
    E["v2"] = lambda t: json.load(open(os.path.join(canon, "results_v2", t, "result.json")))
    src = open(os.path.join(canon, "code", "assay_rejudge_full.py")).read()
    E["judge_temperature"] = float(re.search(r"client\.chat\(model, msg, temperature=([\d.]+)", src).group(1))
    rj = [json.loads(l) for l in open(os.path.join(root, "results", "e11_rejudge.jsonl"))]
    cnt = lambda cond: sum(1 for d in rj if d["cond"] == cond)
    E["e11_calls"] = {"F": cnt("F"), "FI": cnt("FI"), "retest": cnt("F_retest"),
                      "retest_per_judge": cnt("F_retest") // len({d["model"] for d in rj if d["cond"] == "F_retest"}),
                      "undef_FI": sum(1 for d in rj if d["cond"] == "FI" and d["accept"] is None),
                      "undef_F": sum(1 for d in rj if d["cond"] == "F" and d["accept"] is None)}
    harness = open(os.path.join(root, "evidence", "harness_bigred2.log")).read()
    E["harness_pass"] = harness.count("[PASS]") if "[FAIL]" not in harness else -1
    main_tex = open(os.path.join(paper, "assay_main.tex"), encoding="utf-8").read()
    m = re.search(r"planned forfeiture test, and why we replaced it\.\}(.*?)\$([-+]?\d\.\d+)\$", main_tex, re.S)
    E["planned_value_printed"] = m.group(2) if m else None
    m = re.search(r"Appendix~A\.6 lists\s+(\w+)\s+departures", main_tex)
    E["a6_word"] = m.group(1) if m else None
    E["validation"] = json.load(open(os.path.join(canon, "results", "e4_validation.json")))
    E["r89_labeled_null"] = bool(re.search(r"own grader\s*\(\$[-+\d.]+\$,?\s*(its\s+)?null", main_tex))
    app = open(os.path.join(paper, "assay_appendix.tex"), encoding="utf-8").read()
    a6 = re.search(r"\\section\{Deviations from the experiment plan\}(.*?)\\end\{enumerate\}", app, re.S)
    E["a6_items"] = a6.group(1).count(r"\item") if a6 else 0
    entries, claims = build(R, E)
    docs = {"main": "assay_main.tex", "appendix": "assay_appendix.tex", "abstract_txt": "assay_abstract_openreview.txt"}
    texts = {}
    for k, fn in docs.items():
        t = open(os.path.join(paper, fn), encoding="utf-8").read()
        if k == "abstract_txt":
            t = t.replace("\u2212", "-").replace("\u2013", "--").replace("\u2014", "---")
        texts[k] = normalize(t)
    out = []
    for e in entries:
        text, lines = texts[e["doc"]]
        want = [fmt(v) for v, fmt in e["vals"]]
        hits = list(pattern(e["ctx"]).finditer(text))
        if not hits:
            out.append({**e, "line": None, "paper": None, "regenerated": want, "status": "CONTEXT NOT FOUND"})
            continue
        for m in hits:
            got = [g.rstrip(",") for g in m.groups()]
            same = [g.replace(",", "").lower() == w.replace(",", "").lower() for g, w in zip(got, want)]
            out.append({**e, "line": lines[m.start()], "paper": got, "regenerated": want,
                        "status": "MATCH" if all(same) else "MISMATCH",
                        "mismatched_slots": [i for i, s in enumerate(same) if not s]})
    return out, claims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="fresh pipeline run (results*/, configs/, data/, evidence/)")
    ap.add_argument("--paper", required=True, help="directory with assay_main.tex, assay_appendix.tex, abstract txt")
    ap.add_argument("--canon", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="project root holding results/e9_review_e11.json (hand coding; not regenerated)")
    ap.add_argument("--out-json"); ap.add_argument("--out-csv")
    a = ap.parse_args()
    out, claims = run(a.root, a.paper, a.canon)
    n_num = sum(len(o["vals"]) for o in out)
    bad = [o for o in out if o["status"] != "MATCH"]
    for o in out:
        tag = {"MATCH": "ok ", "MISMATCH": "BAD", "CONTEXT NOT FOUND": "???"}[o["status"]]
        if o["status"] != "MATCH":
            print(f"[{tag}] {o['doc']}:{o['line']} {o['loc']}: paper {o['paper']} vs regenerated {o['regenerated']}  <- {o['src']}")
    for c in claims:
        if not c["pass"]:
            print(f"[CLAIM FAILS] {c['loc']}: {c['claim']}  <- {c['src']}")
    ok_claims = sum(c["pass"] for c in claims)
    print(f"{len(out) - len(bad)}/{len(out)} located statements match ({n_num} numbers); "
          f"{sum(o['status'] == 'MISMATCH' for o in out)} mismatched, {sum(o['status'] == 'CONTEXT NOT FOUND' for o in out)} not found; "
          f"claims {ok_claims}/{len(claims)}")
    if a.out_json:
        json.dump({"statements": [{k: v for k, v in o.items() if k != "vals"} | {"regenerated_raw": [x for x, _ in o["vals"]]} for o in out],
                   "claims": claims}, open(a.out_json, "w"), indent=1, default=str)
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["status", "doc", "line", "location", "paper_values", "regenerated_values", "source"])
            for o in out:
                w.writerow([o["status"], o["doc"], o["line"], o["loc"], " | ".join(o["paper"] or []), " | ".join(o["regenerated"]), o["src"]])
            for c in claims:
                w.writerow(["CLAIM PASS" if c["pass"] else "CLAIM FAIL", "main", "", c["loc"], c["claim"], "", c["src"]])
    raise SystemExit(1 if bad or ok_claims < len(claims) else 0)


if __name__ == "__main__":
    main()
