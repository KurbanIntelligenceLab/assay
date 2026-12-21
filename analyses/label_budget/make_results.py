"""Collect headline numbers into results.json (detailed outputs stay in the *_results.json files)."""
import json, numpy as np
O = "/home/claude/rb/out/ws3_samplesize_value/"
san = json.load(open(O + "sanity.json"))
sub = json.load(open(O + "subsample_results.json"))
ext = json.load(open(O + "extend_results.json"))
val = json.load(open(O + "value_results.json"))
fre = json.load(open(O + "freed_results.json"))
J = ["v4_judge_same_family", "v5_judge_cross_family"]
PN = {"v4_judge_same_family": "v3 same-family judge", "v5_judge_cross_family": "v4 cross-family judge",
      "v1_executes": "v1 execution", "v2_schema": "v2 schema", "v6_schema_or_cross": "v5 composite"}


def design_table(scheme, vset, q):
    out = []
    for n in sub["config"]["n_tasks"]:
        for m in sub["config"]["m"]:
            xs = [x for x in sub["designs"] if x["scheme"] == scheme and x["vkey"] in vset and x["n_tasks"] == n and x["m"] == m]
            Q = [x[q] for x in xs]
            out.append({"n_tasks": n, "m": m, "N_labelled": n * m,
                        "mean_wrong_attempts": round(float(np.mean([x["mean_wrong"] for x in xs])), 1),
                        "abs_err_q90_worst": round(max(z["abs_err_q90"] for z in Q), 3),
                        "p_within_05_worst": round(min(z["p_within_05"] for z in Q), 3),
                        "p_within_05_mean": round(float(np.mean([z["p_within_05"] for z in Q])), 3),
                        "p_within_10_worst": round(min(z["p_within_10"] for z in Q), 3),
                        "p_within_10_mean": round(float(np.mean([z["p_within_10"] for z in Q])), 3),
                        "p_defined_worst": round(min(z["p_defined"] for z in Q), 3)})
    return out


def equalN(scheme):
    rows = []
    for designs in [[(5, 10), (10, 5), (50, 1)], [(10, 10), (20, 5), (50, 2)], [(30, 5), (50, 3)], [(10, 3), (30, 1)]]:
        for n, m in designs:
            xs = [x for x in sub["designs"] if x["scheme"] == scheme and x["vkey"] in J and x["n_tasks"] == n and x["m"] == m]
            rows.append({"n_tasks": n, "m": m, "N": n * m, "alpha_sd_mean": round(float(np.mean([x["alpha_sd"] for x in xs])), 3),
                         "p_within_10_mean": round(float(np.mean([x["alpha"]["p_within_10"] for x in xs])), 3)})
    return rows


def ext_table(m, vset=J):
    out = []
    for n in ext["config"]["n_tasks"]:
        xs = [x for x in ext["rows"] if x["vkey"] in vset and x["n_tasks"] == n and x["m"] == m]
        out.append({"n_tasks": n, "m": m, "N": n * m,
                    "wrong_range": [round(min(x["mean_wrong"] for x in xs)), round(max(x["mean_wrong"] for x in xs))],
                    "alpha_p05_worst": round(min(x["alpha_p05"] for x in xs), 3), "alpha_p05_best": round(max(x["alpha_p05"] for x in xs), 3),
                    "alpha_p10_worst": round(min(x["alpha_p10"] for x in xs), 3), "alpha_p10_best": round(max(x["alpha_p10"] for x in xs), 3),
                    "eta_p10_worst": round(min(x["eta_p10"] for x in xs), 3)})
    return out


def forfeit_table(scheme):
    out = []
    for n, m in [(10, 2), (20, 2), (30, 2), (50, 2), (50, 3), (50, 5)]:
        xs = [x for x in sub["designs"] if x["scheme"] == scheme and x["vkey"] in J and x["n_tasks"] == n and x["m"] == m]
        A_ = [x["forfeit_vs_fulllog_plugin"] for x in xs]; B_ = [x["forfeitB_vs_measured"] for x in xs]
        out.append({"n_tasks": n, "m": m,
                    "const_rate_plugin_vs_fulllog_plugin_q90_worst": round(max(z["abs_err_q90"] for z in A_), 3),
                    "const_rate_plugin_p_within_05_mean": round(float(np.mean([z["p_within_05"] for z in A_])), 3),
                    "label_light_vs_measured_p_within_10_worst": round(min(z["p_within_10"] for z in B_), 3),
                    "label_light_vs_measured_p_within_05_mean": round(float(np.mean([z["p_within_05"] for z in B_])), 3)})
    return out


def det_table(scheme):
    out = {}
    for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
        for pr in ["a1->a2", "a3->a4"]:
            xs = [x for x in sub["detection"] if x["vkey"] == v and x["pair"] == pr and x["scheme"] == scheme]
            out[f"{PN[v]}|{pr}"] = {"true_alpha_increase": round(xs[0]["true_alpha_increase"], 3),
                                    "by_design": {f"{x['n_tasks']}x{x['m']}": [round(x["p_sign_correct"], 2), round(x["p_detected_one_sided_5pct"], 2)]
                                                  for x in xs}}
    return out


truth = {a: {PN[v]: {k: round(t[v][k], 3) for k in ["eta", "alpha", "margin", "forfeit_measured", "forfeit_plugin_fulllog",
                                                   "forfeitB_fulllog_eta", "icc_alpha_within_pair", "icc_alpha_within_repo"]}
             for v in PN} for a, t in sub["truth"].items()}

p1, c1 = val["part1_point"], val["part1_ci95"]
part1 = {}
for v in PN:
    part1[PN[v]] = {k: {"point": p1[v][k], "ci95": c1[f"{v}/{k}"]} for k in p1[v]}
part2 = {}
for v in ["v4_judge_same_family", "v5_judge_cross_family", "v1_executes"]:
    part2[PN[v]] = {}
    for key, d in val["part2_deltas_point"][v].items():
        part2[PN[v]][key] = {k: {"point": d[k], "ci95": val["part2_deltas_ci95"][f"{v}/{key}/{k}"],
                                 "random_order_mean": val["part2_deltas_randomorder_mean"][f"{v}/{key}/{k}"]} for k in d}

deff = {}
for m in sub["config"]["m"]:
    de = []
    for x in sub["designs"]:
        if x["scheme"] == "taskWR" and x["vkey"] in J and x["m"] == m:
            al = sub["truth"][x["agent"]][x["vkey"]]["alpha"]
            de.append(x["alpha_sd"] ** 2 / (al * (1 - al) / x["mean_wrong"]))
    deff[f"m={m}"] = {"mean": round(float(np.mean(de)), 2), "range": [round(min(de), 2), round(max(de), 2)]}

res = {
    "workstream": "ws3_samplesize_value",
    "sanity": san,
    "sanity_discrepancies": {
        "samefamily_strata": "hardest stratum 0.546 (paper 0.56; stratum 1 = 0.564), easiest 0.141 (paper 0.11); measured slope -0.585 (paper -0.60), predicted -0.579 (paper -0.58)",
        "order_test_paired_diff": "+0.0036 (paper +0.002); null CI [-0.019, 0.017] (paper ~[-0.018, 0.017])",
        "table1_samefamily_alpha": "0.463 (paper 0.47)",
        "table3_rotation": "cross-family judge, B=3: Uniform gap 27 reproduced exactly; Rotation gap 24 [8,43] in logged order, 23.5 mean over random orders (paper 26 [9,44])",
        "impact": "none of the WS3 analyses use the strata or the order test; all inputs used here (Table 1 rates, pair-level forfeiture and CIs, 182/222 split, 71% share, correct shares) reproduce",
    },
    "A_sample_size": {
        "truth_per_agent": truth,
        "cost_per_agent": sub["cost"],
        "alpha_judges_task_sampling": design_table("task", J, "alpha"),
        "alpha_judges_repo_sampling": design_table("repo", J, "alpha"),
        "alpha_judges_superpopulation": design_table("taskWR", J, "alpha"),
        "eta_judges_task_sampling": design_table("task", J, "eta"),
        "margin_judges_task_sampling": design_table("task", J, "margin"),
        "alpha_freechecks_task_sampling": design_table("task", ["v1_executes", "v2_schema", "v6_schema_or_cross"], "alpha"),
        "equal_N_design_effect_superpopulation": equalN("taskWR"),
        "equal_N_design_effect_task": equalN("task"),
        "extended_superpopulation_m2": ext_table(2),
        "extended_superpopulation_m1": ext_table(1),
        "extended_superpopulation_m3": ext_table(3),
        "rule_superpopulation": ext["rule"],
        "design_effect_alpha_vs_binomial_superpopulation": deff,
        "forfeiture_propagation_task": forfeit_table("task"),
        "forfeiture_propagation_superpopulation": forfeit_table("taskWR"),
        "selfdebug_detection_task_sampling_[p_sign_correct,p_detected]": det_table("task"),
        "selfdebug_detection_repo_sampling_[p_sign_correct,p_detected]": det_table("repo"),
        "full_log_alpha_task_bootstrap_sd": {"a1": [0.043, 0.037], "a2": [0.048, 0.042], "a3": [0.049, 0.053], "a4": [0.048, 0.051],
                                             "_note": "[same-family, cross-family]; task-level bootstrap within agent, 2000 draws, seed 3"},
        "config": {"subsample": sub["config"], "extended": ext["config"]},
    },
    "B_value_accounting": {
        "per_pair_K10": part1,
        "shared_budget_replays": part2,
        "freed_attempts_lemma31": fre,
        "config": val["config"],
    },
}
json.dump(res, open(O + "results.json", "w"), indent=1)
print("written")
