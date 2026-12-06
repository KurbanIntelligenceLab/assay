"""Writes results_v2/T13/summary.md from the result dict of assay_v2_T13.py."""

CELLS = [("DeepSeek", "DeepSeek"), ("DeepSeek", "Claude"), ("Claude", "Claude"), ("Claude", "DeepSeek")]


def f(x):
    return f"{x:+.2f}"


def ci(c):
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def write_summary(res, path):
    V, C, Rs, D, G = (res["validation"], res["composition"], res["restricted_delta_alpha"],
                      res["decomposition"]["v2_schema"], res["decision_gate"])
    lit = V["literal_production_code_equivalence"]
    L = []
    L.append("# T13: is the scaffold effect on the judges' false accepts compositional?\n")
    L.append("**What.** Within one judge model and one solver backbone, judges accept a self-debug agent's wrong "
             "attempts more often than a direct agent's (Delta-alpha, results/e11.json, FI). We test whether this is "
             "composition (self-debug's wrong programs more often run and write their output, v1/v2, and judges accept "
             "such outputs whoever wrote them) or susceptibility (repair makes a wrong program look right). "
             "**How.** Primary log results_e11FI/attempts.jsonl (4,080 attempts). Judge m's verdict = v4 if m was the "
             "agent's v4 judge else v5; undefined verdicts excluded. Estimator = production `scaffold()` of "
             "stage_e11: sum_t w_t (mean_debug,t - mean_direct,t) / sum_t w_t, w_t = min(n_debug,t, n_direct,t); "
             "95% CI from 2,000 repository-cluster bootstrap resamples (30 clusters), seed 7. "
             f"**Command:** `{res['command']}` (runtime {res['runtime_seconds']} s).\n")
    L.append(f"**Validation.** All 8 FI contrasts of e11.json (4 cells x wrong_alpha/correct_eta; estimate, CI, p, n) "
             f"reproduced: {'PASS' if V['all_pass'] else 'FAIL'}, max abs diff {V['max_abs_diff']:.1e}. The vectorised "
             f"bootstrap equals the verbatim production code on the first {lit['contrasts'][next(iter(lit['contrasts']))]['draws']} "
             f"draws of all {len(lit['contrasts'])} contrasts ({'PASS' if lit['all_pass'] else 'FAIL'}, max diff "
             f"{lit['max_abs_diff']:.1e}).\n")
    L.append("**Composition (wrong attempts, self-debug minus direct).** "
             + "; ".join(f"{s} solvers (n = {C['solver=' + s]['v2_schema']['n_attempts']} attempts, "
                         f"{C['solver=' + s]['v2_schema']['n_tasks_contributing']} tasks): executes "
                         f"{C['solver=' + s]['v1_executes']['weighted_level_direct']:.2f} -> "
                         f"{C['solver=' + s]['v1_executes']['weighted_level_debug']:.2f}, "
                         f"diff {f(C['solver=' + s]['v1_executes']['estimate'])} {ci(C['solver=' + s]['v1_executes']['ci'])}; "
                         f"schema pass {C['solver=' + s]['v2_schema']['weighted_level_direct']:.2f} -> "
                         f"{C['solver=' + s]['v2_schema']['weighted_level_debug']:.2f}, "
                         f"diff {f(C['solver=' + s]['v2_schema']['estimate'])} {ci(C['solver=' + s]['v2_schema']['ci'])}"
                         for s in ("DeepSeek", "Claude")) + ".\n")
    L.append("**Delta-alpha by stratum and shift-share decomposition (v2).** n = wrong attempts (debug/direct), "
             "tasks = tasks with both agents in the stratum.\n")
    L.append("| judge / solver | all wrong | within v1 pass | within v2 pass (n; tasks) | composition part | within part |")
    L.append("|---|---|---|---|---|---|")
    for j, s in CELLS:
        k = f"judge={j}|solver={s}"
        a, v1, v2, d = Rs[k]["all_wrong"], Rs[k]["v1_pass"], Rs[k]["v2_pass"], D[k]
        L.append(f"| {j} / {s} | {f(a['estimate'])} {ci(a['ci'])} (n={a['n_attempts']}; {a['n_tasks_contributing']}) "
                 f"| {f(v1['estimate'])} {ci(v1['ci'])} "
                 f"| {f(v2['estimate'])} {ci(v2['ci'])} ({v2['n_debug']}/{v2['n_direct']}; {v2['n_tasks_contributing']}) "
                 f"| {f(d['composition_part']['estimate'])} {ci(d['composition_part']['ci'])} "
                 f"| {f(d['within_part']['estimate'])} {ci(d['within_part']['ci'])} |")
    L.append("")
    L.append("Decomposition (exact, per cell, same task weights w_t and bootstrap draws as the total): pi_s = weighted "
             "v2-pass share, a+_s / a-_s = weighted acceptance among v2-pass / v2-fail wrong attempts, "
             "alpha_s = pi_s a+_s + (1 - pi_s) a-_s. "
             "Delta-alpha = (pi_dbg - pi_dir)(abar+ - abar-) [composition] + pibar (a+_dbg - a+_dir) + "
             "(1 - pibar)(a-_dbg - a-_dir) [within], bars = two-side means; identity residual < 1e-12. "
             "Composition part / total = "
             + ", ".join(f"{D[f'judge={j}|solver={s}']['composition_share_of_total']:.2f}" for j, s in CELLS)
             + " (table order): above 1 because, pooled over tasks, the self-debug agent's schema-passing wrong "
             "outputs are accepted less often (a+ " + ", ".join(
                 f"{D[f'judge={j}|solver={s}']['levels']['a_plus_dbg']:.2f} vs "
                 f"{D[f'judge={j}|solver={s}']['levels']['a_plus_dir']:.2f}" for j, s in CELLS)
             + ").\n")
    L.append(f"**Decision gate: {G['verdict']}.** {G['statement']} {G['contribution_2']}\n")
    L.append("**Table 1 panel B (unrestricted FI; Delta = self-debug minus direct).**\n")
    L.append("| judge / solver | Delta-eta | Delta-alpha | Delta-alpha 95% CI | n wrong / correct (tasks) |")
    L.append("|---|---|---|---|---|")
    for r in res["table1_panelB"]:
        L.append(f"| {r['judge']} / {r['solver']} | {r['delta_eta']:+.2f} | {r['delta_alpha']:+.2f} | "
                 f"[{r['delta_alpha_ci'][0]:.2f}, {r['delta_alpha_ci'][1]:.2f}] | {r['n_wrong']} / {r['n_correct']} "
                 f"({r['tasks_wrong']} / {r['tasks_correct']}) |")
    L.append("")
    L.append("**Caveats.** (i) v2 pass is itself moved by the scaffold (post-treatment), so the within-stratum "
             "contrast compares different selections of wrong programs; it tests whether a residual exists, not a "
             "causal susceptibility effect. (ii) 'Vanishes' means no CI above 0; upper bounds (up to "
             + f"{max(Rs[f'judge={j}|solver={s}']['v2_pass']['ci'][1] for j, s in CELLS):.2f}) do not exclude a "
             "small residual. (iii) v1 and v2 almost coincide (v2 implies v1; 46 of 4,080 attempts differ), so the "
             "v1 results duplicate v2. (iv) The pooled 'within part' also absorbs across-task mix; the within-task "
             "v2-pass contrast is the cleaner test and is the one the gate uses. (v) Descriptive, not pre-registered; "
             "bootstrap p-values are in result.json, no multiplicity correction.\n")
    with open(path, "w") as fh:
        fh.write("\n".join(L))
