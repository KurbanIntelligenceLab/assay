"""
assay_pipeline.py -- runs E2 through E9 offline from one attempt log.

    python3 code/assay_pipeline.py --config configs/production/e11FI.yaml --stage all

(from the supplement root; paths in the config are relative to it)

Every stage reads results/attempts.jsonl and writes results/<stage>.json.
Nothing here contacts a model; the expensive step (E1) is paid once and
everything below is a replay.

ANTI-FABRICATION
  * There is no default, no fallback and no synthetic path in this file. If
    the log is absent, malformed, or missing a field, the stage RAISES.
  * Quantities that are undefined for a task (for example v3 agreement with
    one executable attempt) stay undefined and are counted, never imputed.
  * No number in this file is a result. Every number it prints was computed
    from the log you supply.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assay_metrics import (  # noqa: E402
    withdrawal_capped, precision, expected_attempts, deconfound_difficulty,
    estimate_verifier_rates, pooled_precision, shipment_precision,
    verifier_correlation, kendall_tau, replay_attempts, e4_cells,
    e4_endpoints, e4_null_calibration, e4_null_conditional, e4_null_permutation,
    e4b_profile, e4c_profile, e8_per_pair, e8_aggregate,
    _replay_many, expected_attempts_unbiased, e3_replay, holm, loao_stratifier_key,
    VLTAModel, Policy, simulate_policy,
    expected_yield_lp, policy_uniform, policy_index,
)

REQUIRED = ("agent", "task", "attempt", "correct", "cost_tokens", "verifiers")


# --------------------------------------------------------------------------
def load_config(path):
    import yaml
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    missing = []
    if cfg["portfolio"].get("repo_commit") in (None, ""):
        missing.append("portfolio.repo_commit")
    agent_ids = [a.get("id") for a in cfg["agents"]]
    if len(agent_ids) != len(set(agent_ids)):
        missing.append("agents must have unique ids")
    families = set()
    cells = set()
    for a in cfg["agents"]:
        if a.get("backbone") in (None, ""):
            missing.append(f"agents[{a['id']}].backbone")
        if a.get("model_family") in (None, ""):
            missing.append(f"agents[{a['id']}].model_family")
        else:
            families.add(a["model_family"])
            cells.add((a["model_family"], a.get("scaffold")))
        if not a.get("temperature", 0) > 0:
            missing.append(f"agents[{a['id']}].temperature must be > 0")
    expected_cells = {
        ("open_weight", "direct"), ("open_weight", "self_debug"),
        ("proprietary", "direct"), ("proprietary", "self_debug"),
    }
    if cells != expected_cells:
        missing.append("agents must fill the four backbone-family x scaffold cells")
    enabled = set(cfg["verifiers"].get("enabled", []))
    if {"v4_judge_same_family", "v5_judge_cross_family"} & enabled:
        judge_models = cfg["verifiers"].get("judge_models", {})
        for family in sorted(families):
            if judge_models.get(family) in (None, ""):
                missing.append(f"verifiers.judge_models.{family}")
    if missing:
        raise SystemExit(
            "config is incomplete; refusing to run:\n  " + "\n  ".join(missing) +
            "\nThese are not defaults we can guess. A run whose provenance is "
            "unrecorded cannot be reported."
        )
    if cfg["analysis"]["persistence_limit"] > cfg["logging"]["attempts_per_pair"]:
        raise SystemExit("analysis.persistence_limit exceeds logging.attempts_per_pair")
    return cfg


def load_log(path, pub_map_path):
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} does not exist. Run E1 first (assay_e1_logging.py). "
            "There is no synthetic substitute in this pipeline by design."
        )
    rows = []
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for k in REQUIRED:
                if k not in rec:
                    raise SystemExit(f"{path}:{ln} missing required field '{k}'")
            # A non-boolean label means the logger could not reach the evaluator or
            # the grader. `bool(None)` is False, so accepting it here would convert
            # an outage of ours into "the agent was wrong" and shift every rate the
            # paper reports. The logger is supposed to abandon such pairs; if one
            # reached the file, stop rather than average it in.
            if not isinstance(rec["correct"], bool):
                raise SystemExit(
                    f"{path}:{ln} has correct={rec['correct']!r} for "
                    f"{rec.get('agent')}/{rec.get('task')}/{rec.get('attempt')}. "
                    "That is an infrastructure failure, not a measurement. Re-run "
                    "those pairs or drop them explicitly; do not analyse them.")
            rows.append(rec)
    if not rows:
        raise SystemExit(f"{path} is empty")
    if not os.path.exists(pub_map_path):
        raise SystemExit(
            f"{pub_map_path} missing. The bootstrap resamples PUBLICATIONS, not "
            "tasks: tasks drawn from one paper share data and failure modes, and "
            "a task-level bootstrap makes every interval in the paper too narrow."
        )
    pub = json.load(open(pub_map_path))
    unknown = sorted({r["task"] for r in rows} - set(pub))
    if unknown:
        raise SystemExit(f"{len(unknown)} task(s) absent from the publication map, e.g. {unknown[:3]}")
    return rows, pub


def as_arrays(rows, verifier, K):
    """(pairs x K) correctness and accept matrices for one verifier.

    Attempts whose verifier bit is undefined are dropped from that verifier's
    analysis and counted; they are never coerced to False.
    """
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[(r["agent"], r["task"])][r["attempt"]] = r
    pairs, corr, acc, undef, short = [], [], [], 0, 0
    for key in sorted(by_pair):
        recs = by_pair[key]
        idx = sorted(recs)[:K]
        if len(idx) < K:
            short += 1
            continue
        bits = [recs[j]["verifiers"].get(verifier) for j in idx]
        if any(b is None for b in bits):
            undef += 1
            continue
        pairs.append(key)
        corr.append([bool(recs[j]["correct"]) for j in idx])
        acc.append([bool(b) for b in bits])
    if not pairs:
        raise SystemExit(f"no usable pairs for verifier {verifier}")
    return (pairs, np.array(corr, bool), np.array(acc, bool),
            {"undefined_pairs": undef, "short_pairs": short})


def cluster_bootstrap(pairs, pub, stat_fn, n_boot, seed):
    """Resample PUBLICATIONS with replacement; recompute the statistic."""
    return cluster_bootstrap_p(pairs, pub, stat_fn, n_boot, seed)[:3]


def cluster_bootstrap_p(pairs, pub, stat_fn, n_boot, seed):
    """cluster_bootstrap plus a two-sided sign p-value from the same draws.

    p = 2 min(P*(stat <= 0), P*(stat >= 0)): how often a resample puts the
    statistic on the other side of zero. Used only for the Holm step across
    E4b, E4c, E3, E6 and E8; the intervals are unchanged.
    """
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, (_, task) in enumerate(pairs):
        groups[pub[task]].append(i)
    keys = sorted(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        idx = [i for k in pick for i in groups[keys[k]]]
        try:
            out.append(stat_fn(np.array(idx)))
        except Exception:
            continue
    if len(out) < 0.5 * n_boot:
        raise SystemExit("more than half of bootstrap resamples failed; investigate")
    a = np.array(out, float)
    f = a[np.isfinite(a)]
    p = float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))) if len(f) else float("nan")
    return float(np.nanmean(a)), float(np.nanquantile(a, .025)), float(np.nanquantile(a, .975)), p


# --------------------------------------------------------------------------
def stage_e2(cfg, rows, pub):
    """Verifier characterization: eta, alpha, margin, cost, transfer."""
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    out = {}
    for v in cfg["verifiers"]["enabled"]:
        pairs, corr, acc, notes = as_arrays(rows, v, K)
        est = estimate_verifier_rates(corr.ravel(), acc.ravel())

        def margin(idx):
            c, a = corr[idx].ravel(), acc[idx].ravel()
            if c.sum() == 0 or (~c).sum() == 0:
                return float("nan")
            return float(a[c].mean() - a[~c].mean())

        m, lo, hi = cluster_bootstrap(pairs, pub, margin, bs["resamples"], bs["seed"])
        # What running THIS check costs per attempt. It used to read cost_tokens,
        # which is solver + both judges, so every judge was reported at the price
        # of a whole attempt. The row carries the split in `cost`: v4 and v5 are
        # one judge call each, v6 = v2 OR v5 needs the v5 call, v1 and v2 are free.
        src = {"v4": "v4", "v5": "v5", "v6": "v5"}.get(v[:2])
        def _mean(field):
            vals = [float((r.get("cost") or {}).get(f"{src}_{field}") or 0.0)
                    for r in rows if r["verifiers"].get(v) is not None]
            return float(np.mean(vals)) if vals else float("nan")
        out[v] = {"eta": est["eta"], "alpha": est["alpha"], "margin": est["gap"],
                  "margin_ci": [lo, hi], "identified": not (lo <= 0 <= hi),
                  "check_tokens_per_attempt": _mean("tokens") if src else 0.0,
                  "check_usd_per_attempt": _mean("usd") if src else 0.0,
                  **notes,
                  "per_agent": _e2_per_agent(pairs, corr, acc, pub, bs),
                  "transfer_by_domain": _e2_transfer(pairs, corr, acc, pub, bs, rows)}
    return out


def _rates(c, a):
    c, a = c.ravel(), a.ravel()
    eta = float(a[c].mean()) if c.any() else float("nan")
    alp = float(a[~c].mean()) if (~c).any() else float("nan")
    return eta, alp


def _e2_per_agent(pairs, corr, acc, pub, bs):
    """Agent-invariance (paper Sec. 6, E2): eta and alpha per agent, and each
    agent against the others ON THE SAME TASKS.

    Raw per-agent rates mix the verifier with the task mix: a strong agent's
    correct attempts sit on harder tasks, where a judge may accept less, so its
    eta can differ with no agent effect at all. The within-task difference
    compares an agent's accept rate on correct (wrong) attempts with the other
    agents' on the same task, averaged over tasks where both have such attempts,
    weighted by the smaller count -- the agent effect with the task held fixed.
    Publication-clustered intervals throughout.
    """
    agents = sorted({a for a, _ in pairs})
    ag = np.array([a for a, _ in pairs]); tk = np.array([t for _, t in pairs])
    out = {}

    def within(idx, a, correct_side):
        idx = np.asarray(idx)
        num = den = 0.0
        for t in np.unique(tk[idx]):
            here = idx[tk[idx] == t]
            mine, other = here[ag[here] == a], here[ag[here] != a]
            if not len(mine) or not len(other):
                continue
            cm, am = corr[mine].ravel(), acc[mine].ravel()
            co, ao = corr[other].ravel(), acc[other].ravel()
            sm = cm if correct_side else ~cm
            so = co if correct_side else ~co
            if not sm.any() or not so.any():
                continue
            w = min(sm.sum(), so.sum())
            num += w * (am[sm].mean() - ao[so].mean()); den += w
        return num / den if den else float("nan")

    everything = np.arange(len(pairs))
    for a in agents:
        mine = np.where(ag == a)[0]
        eta, alp = _rates(corr[mine], acc[mine])
        sub = [pairs[i] for i in mine]
        d = {"eta": eta, "alpha": alp,
             "eta_ci": list(cluster_bootstrap(sub, pub, lambda i, m=mine: _rates(corr[m[i]], acc[m[i]])[0],
                                              bs["resamples"] // 10, bs["seed"])[1:]),
             "alpha_ci": list(cluster_bootstrap(sub, pub, lambda i, m=mine: _rates(corr[m[i]], acc[m[i]])[1],
                                                bs["resamples"] // 10, bs["seed"])[1:])}
        for side, name in ((True, "eta"), (False, "alpha")):
            m_, lo_, hi_, p_ = cluster_bootstrap_p(pairs, pub, lambda i, a=a, s=side: within(i, a, s),
                                                   bs["resamples"] // 10, bs["seed"])
            d[f"{name}_minus_others_same_task"] = within(everything, a, side)
            d[f"{name}_minus_others_same_task_ci"] = [lo_, hi_]
            d[f"{name}_minus_others_same_task_p"] = p_
        out[a] = d
    return out


def _e2_transfer(pairs, corr, acc, pub, bs, rows):
    """Transfer across disciplines (paper Sec. 6, E2): rates estimated on the
    other domains, against the rates measured on the held-out domain.

    E3's index policies use rates estimated away from the task; this is how far
    such a held-out estimate lands from the truth, one discipline at a time.
    """
    dom = {}
    for r in rows:
        dom[(r["agent"], r["task"])] = r["domain"]
    d_arr = np.array([dom[p] for p in pairs])
    out = {}
    for D in sorted(set(d_arr)):
        inn = np.where(d_arr == D)[0]; outs = np.where(d_arr != D)[0]
        e_in, a_in = _rates(corr[inn], acc[inn]); e_out, a_out = _rates(corr[outs], acc[outs])
        sub = [pairs[i] for i in inn]
        ci_e = cluster_bootstrap(sub, pub, lambda i, m=inn: _rates(corr[m[i]], acc[m[i]])[0],
                                 bs["resamples"] // 10, bs["seed"])[1:]
        ci_a = cluster_bootstrap(sub, pub, lambda i, m=inn: _rates(corr[m[i]], acc[m[i]])[1],
                                 bs["resamples"] // 10, bs["seed"])[1:]
        out[D] = {"n_pairs": int(len(inn)),
                  "eta_heldout_domain": e_in, "eta_heldout_ci": list(ci_e), "eta_from_others": e_out,
                  "alpha_heldout_domain": a_in, "alpha_heldout_ci": list(ci_a), "alpha_from_others": a_out,
                  "eta_transfers": bool(ci_e[0] <= e_out <= ci_e[1]) if np.isfinite(e_in) else None,
                  "alpha_transfers": bool(ci_a[0] <= a_out <= ci_a[1]) if np.isfinite(a_in) else None}
    return out


def stage_e4(cfg, rows, pub):
    """Primary experiment: measured vs predicted forfeited effort."""
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    vs = list(cfg["verifiers"]["enabled"])
    mode = cfg["analysis"].get("pair_set", "strict")
    if mode not in ("strict", "intersection"):
        raise SystemExit(f"analysis.pair_set must be 'strict' or 'intersection', not {mode!r}")

    per_verifier = {v: as_arrays(rows, v, K) for v in vs}
    sets = {v: set(per_verifier[v][0]) for v in vs}
    common = set.intersection(*sets.values())

    dropped = {v: sorted(sets[v] - common) for v in vs if sets[v] - common}
    if any(sets[v] != common for v in vs):
        if mode == "strict":
            v = next(v for v in vs if sets[v] != common)
            raise SystemExit(
                f"verifier {v} is defined on a different pair set "
                f"({len(sets[v])} vs {len(common)} common). Crossing "
                "verifiers with strata requires a common pair set; set "
                "analysis.pair_set: intersection to restrict explicitly, rather "
                "than letting it happen silently."
            )
        # A pair is dropped when ANY enabled verifier is undefined on it, so the
        # five checks are crossed on identical pairs. Undefined means the judge's
        # reply carried no score even after a roomier retry; the alternative --
        # defaulting it -- is a silent shift in alpha, which is the thing this
        # whole design exists to avoid.
        pairs = sorted(common)
        keep = {v: [i for i, k in enumerate(per_verifier[v][0]) if k in common] for v in vs}
        corr = per_verifier[vs[0]][1][keep[vs[0]]]
        checks = {v: per_verifier[v][2][keep[v]] for v in vs}
    else:
        pairs = per_verifier[vs[0]][0]
        corr = per_verifier[vs[0]][1]
        checks = {v: per_verifier[v][2] for v in vs}

    strat_mode = cfg["analysis"]["stratifier"]
    key = stratifier(cfg, rows, pairs, K)
    pair_set_note = {"mode": mode, "n_pairs_analysed": len(pairs),
                     "n_pairs_logged": len(set().union(*sets.values())),
                     "dropped_per_verifier": {v: len(d) for v, d in dropped.items()},
                     "dropped_pairs": sorted({k for d in dropped.values() for k in d})}
    nc = cfg["analysis"]["null_calibration"]
    est = cfg["analysis"].get("e4_estimator", "perpair")
    null_kind = cfg["analysis"].get("e4_null", "permutation")
    # "halves" (pre-registered: measure on one half of a stratum, predict from
    # the other) or "same" (measure and predict on the same pairs; exact under
    # the permutation null). Whichever is primary, the other is reported beside.
    split = cfg["analysis"].get("e4_split", "halves")
    other = "same" if split == "halves" else "halves"

    def _null(c, chk, k, level=0.95, split=split):
        # PERMUTATION (primary): shuffle each pair's attempt order jointly across
        # correctness and every check. That is exactly the null the identity
        # implies -- order within a pair carries no information -- so nothing is
        # fitted and heterogeneity across pairs is carried as observed.
        # CONDITIONAL (the pre-registered one): redraw accept bits from pooled
        # rates. On logs as heterogeneous as this one it calls a true identity a
        # violation every time; see assay_e4_validate.py and harness check C16.
        if null_kind == "permutation":
            return e4_null_permutation(c, chk, S, K, k, n_sim=nc["simulations"],
                                       seed=nc["seed"], estimator=est, ci_level=level,
                                       split=split)
        return e4_null_conditional(c, chk, S, K, k, n_sim=nc["simulations"],
                                   seed=nc["seed"], estimator=est, ci_level=level)

    cells = e4_cells(corr, checks, S, K, key, est, split)
    obs = e4_endpoints(cells)
    null = _null(corr, checks, key)

    lo, hi = null["paired_diff_null_ci"]
    result = {"observed": obs, "null": null,
              "consistent_with_null": bool(lo <= obs.get("paired_diff", float("nan")) <= hi),
              "stratifier": strat_mode, "null_mode": null["mode"],
              "estimator": est, "split": split,
              "n_cells": obs.get("n_cells"),
              # which pairs this endpoint was computed on, and what was left out
              "pair_set": pair_set_note}
    if null_kind == "permutation":
        o_obs = e4_endpoints(e4_cells(corr, checks, S, K, key, est, other))
        o_null = _null(corr, checks, key, split=other)
        olo, ohi = o_null["paired_diff_null_ci"]
        result["other_split"] = {
            "split": other, "observed": o_obs,
            "null_ci": [olo, ohi], "null_mean": o_null["paired_diff_null_mean"],
            "ols_slope_null_mean": o_null["ols_slope_null_mean"],
            "ols_slope_null_sd": o_null["ols_slope_null_sd"],
            "mde_paired_diff_80pct": o_null["mde_paired_diff_80pct"],
            "consistent_with_null": bool(olo <= o_obs.get("paired_diff", float("nan")) <= ohi)}

    # AS PRE-REGISTERED, reported beside the primary and never instead of it:
    # pooled plug-in estimator against the parametric conditional null. Kept so
    # a reader can see the number the original design would have produced and
    # why it is not the one the paper relies on.
    pre_obs = e4_endpoints(e4_cells(corr, checks, S, K, key, "pooled"))
    pre_null = e4_null_conditional(corr, checks, S, K, key, n_sim=nc["simulations"],
                                   seed=nc["seed"], estimator="pooled")
    plo, phi = pre_null["paired_diff_null_ci"]
    result["as_preregistered"] = {
        "estimator": "pooled", "null": "conditional",
        "paired_diff": pre_obs.get("paired_diff"),
        "null_ci": [plo, phi],
        "consistent_with_null": bool(plo <= pre_obs.get("paired_diff", float("nan")) <= phi),
        "why_not_primary": ("pooled rates plugged into a non-linear identity are "
                            "biased under heterogeneity, and the conditional null "
                            "does not carry heterogeneity; together they refute a "
                            "true identity on logs like this one every time")}

    # LEAVE ONE AGENT OUT. The agents differ widely in competence, so a verdict
    # that only holds because of the weakest one is a statement about that model
    # rather than about agent teams. Recomputing with each agent dropped costs
    # nothing -- it is the same log read four ways -- and a reviewer will ask.
    # The companion leave-one-CHECK-out is pre-registered in the runbook.
    if cfg["analysis"].get("leave_one_agent_out_robustness", True):
        agents = sorted({a for a, _ in pairs})
        drops = {}
        for drop in agents:
            keep = np.array([i for i, (a, _) in enumerate(pairs) if a != drop])
            if len(keep) < 10 * S:
                drops[drop] = {"skipped": "too few pairs left"}
                continue
            sub_checks = {v: checks[v][keep] for v in vs}
            sub_cells = e4_cells(corr[keep], sub_checks, S, K, key[keep], est, split)
            sub_obs = e4_endpoints(sub_cells)
            # One test per agent. At a nominal 5% each, four of them flag a log
            # in which the identity holds about a quarter of the time -- measured
            # 2/8 on planted logs -- so an uncorrected "the verdict moved when we
            # dropped an agent" says nothing. The level is Bonferroni-corrected
            # for the number of drops, and the uncorrected interval is reported
            # beside it so the correction is visible rather than assumed.
            sub_null = _null(corr[keep], sub_checks, key[keep],
                             level=1.0 - 0.05 / max(len(agents), 1))
            sub_null_raw = _null(corr[keep], sub_checks, key[keep], level=0.95)
            slo, shi = sub_null["paired_diff_null_ci"]
            rlo, rhi = sub_null_raw["paired_diff_null_ci"]
            pd_ = sub_obs.get("paired_diff", float("nan"))
            drops[drop] = {"n_pairs": len(keep), "n_cells": sub_obs.get("n_cells"),
                           "paired_diff": pd_,
                           "null_ci": [slo, shi],
                           "null_ci_level": sub_null["ci_level"],
                           "null_ci_uncorrected_95": [rlo, rhi],
                           "consistent_with_null": bool(slo <= pd_ <= shi),
                           "consistent_with_null_uncorrected": bool(rlo <= pd_ <= rhi)}
        result["leave_one_agent_out"] = drops
        live = [d for d in drops.values() if "skipped" not in d]
        verdicts = {d.get("consistent_with_null") for d in live}
        result["verdict_stable_across_agents"] = (len(verdicts) == 1)
        result["verdict_stable_across_agents_uncorrected"] = (
            len({d.get("consistent_with_null_uncorrected") for d in live}) == 1)
        result["loao_multiplicity"] = {
            "n_tests": len(live),
            "per_test_level": 0.05 / max(len(agents), 1),
            "note": "Bonferroni over the agent drops. Uncorrected, this flag fires "
                    "on about a quarter of logs in which the identity holds."}
    return result


def stratifier(cfg, rows, pairs, K):
    """Pre-registered: leave-one-agent-out. Alternatives are robustness only."""
    mode = cfg["analysis"]["stratifier"]
    by = defaultdict(dict)
    for r in rows:
        by[(r["agent"], r["task"])][r["attempt"]] = r
    if mode == "same_attempt":
        return np.array([np.mean([by[k][j]["correct"] for j in sorted(by[k])[:K]])
                         for k in pairs])
    if mode == "oracle_p":
        raise SystemExit("oracle_p needs ground-truth p, which does not exist outside simulation")
    if mode != "leave_one_agent_out":
        raise SystemExit(f"unknown stratifier {mode}")
    per_task = defaultdict(dict)
    for (ag, tk) in by:
        per_task[tk][ag] = np.mean([by[(ag, tk)][j]["correct"] for j in sorted(by[(ag, tk)])[:K]])
    key = []
    for (ag, tk) in pairs:
        others = [v for a2, v in per_task[tk].items() if a2 != ag]
        if not others:
            raise SystemExit(
                f"task {tk} has only one agent, so leave-one-agent-out binning is "
                "undefined. Either add an agent or switch stratifier explicitly."
            )
        key.append(float(np.mean(others)))
    return np.array(key)


def _crossed_inputs(cfg, rows):
    """Pairs on which every enabled check is defined, their correctness and
    accept matrices, and the pre-registered stratifier key. Same pair set as E4
    under analysis.pair_set: intersection."""
    K = cfg["analysis"]["persistence_limit"]
    vs = list(cfg["verifiers"]["enabled"])
    per = {v: as_arrays(rows, v, K) for v in vs}
    common = set.intersection(*[set(per[v][0]) for v in vs])
    if cfg["analysis"].get("pair_set", "strict") == "strict" and any(
            set(per[v][0]) != common for v in vs):
        raise SystemExit("enabled checks are defined on different pair sets; "
                         "set analysis.pair_set: intersection")
    pairs = sorted(common)
    keep = {v: [i for i, k in enumerate(per[v][0]) if k in common] for v in vs}
    corr = per[vs[0]][1][keep[vs[0]]]
    checks = {v: per[v][2][keep[v]] for v in vs}
    key = stratifier(cfg, rows, pairs, K)
    return pairs, corr, checks, key


def stage_e4b(cfg, rows, pub):
    """E4b -- regressivity: is more effort forfeited on the tasks the team finds hardest?

    Three curves per check across difficulty strata: what the log shows, what
    the capped identity predicts for the same pairs, and the K = inf limit
    (1 - precision). The slope against the stratum's success rate is the claim:
    negative = regressive. Publication-clustered bootstrap on every slope.

    Read the measured and predicted slopes together. At K = 10 the reference
    arm on a hard task often runs out of attempts before it closes, which pulls
    measured withdrawal DOWN exactly where the paper says it is largest; on
    planted logs with a withdrawal that is flat at K = inf, the capped slope
    comes out positive (+0.4). So a capped slope that is not negative is not by
    itself a refutation -- the K = inf slope is the one the claim is about, and
    the capped one is what a team with a 10-attempt limit actually experiences.
    """
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    bs = cfg["analysis"]["bootstrap"]
    pairs, corr, checks, key = _crossed_inputs(cfg, rows)
    prof = e4b_profile(corr, checks, key, S, K)
    out = {"n_pairs": len(pairs), "strata": S, "cap": K}
    for v in checks:
        d = prof[v]
        res = {"strata": d["strata"]}
        for which in ("measured", "predicted", "ship_err"):
            m, lo, hi, pv = cluster_bootstrap_p(
                pairs, pub,
                lambda idx, v=v, w=which: e4b_profile(
                    corr, {v: checks[v]}, key, S, K, idx=idx)[v][f"slope_{w}"],
                bs["resamples"], bs["seed"])
            res[f"slope_{which}"] = d[f"slope_{which}"]
            res[f"slope_{which}_ci"] = [lo, hi]
            res[f"slope_{which}_p"] = pv
            res[f"regressive_{which}"] = bool(hi < 0)
        out[v] = res
    out["note"] = ("regressive_* is True when the whole 95% interval of that slope is "
                   "below zero. slope_measured vs slope_predicted is the theory-vs-data "
                   "comparison; slope_ship_err is the K=inf quantity the claim is about.")
    return out


def stage_e4c(cfg, rows, pub):
    """E4c / P2 / Lemma 4.1: correct shipments per attempt are p*eta whatever alpha is.

    Two tests per check, both against the within-pair permutation null:
      flat      -- the pre-registered form: the ratio (shipments per attempt) /
                   (p*eta) across strata of the pair's own false-accept rate
                   should not slope. Honest size (4%), weak power (23-33%).
      direct    -- shipments per attempt over all pairs against order-free
                   attempts. Size 2%, power 82-100% against eta drifting with
                   the attempt index.
    """
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    nc = cfg["analysis"]["null_calibration"]
    pairs, corr, checks, key = _crossed_inputs(cfg, rows)
    out = {"n_pairs": len(pairs)}
    for v, acc in checks.items():
        out[v] = e4c_profile(corr, acc, S, K, n_perm=max(nc["simulations"], 1000),
                             seed=nc["seed"])
    return out


def stage_e8(cfg, rows, pub):
    """E8 -- regime: do stop-and-ship and best-of-n selection differ at matched
    expected attempts? The positioning of the paper rests on "yes"; the
    reporting rule withdraws it if they coincide. Judges only (v4, v5): they are
    the checks with a continuous score to rank on. Publication-clustered
    bootstrap on every difference, and a two-sided bootstrap p-value for the
    Holm step across E4b, E4c, E3, E6, E8.
    """
    K = cfg["analysis"]["persistence_limit"]
    thr = float(cfg["verifiers"].get("judge_accept_threshold", 50))
    bs = cfg["analysis"]["bootstrap"]
    n_boot = bs["resamples"]
    out = {"threshold": thr, "cap": K}
    for j, vname in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
        pairs, corr, acc, _ = as_arrays(rows, vname, K)
        by = defaultdict(dict)
        for r in rows:
            by[(r["agent"], r["task"])][r["attempt"]] = r
        score = np.array([[float(by[k][a]["judge_scores"][j]) for a in sorted(by[k])[:K]]
                          for k in pairs])
        pp = e8_per_pair(corr, score, thr, K)
        res = e8_aggregate(pp, None, K)
        diffs = ("diff_yield", "diff_precision", "diff_yield_thresholded",
                 "diff_precision_thresholded")
        rng = np.random.default_rng(bs["seed"])
        groups = defaultdict(list)
        for i, (_, t) in enumerate(pairs):
            groups[pub[t]].append(i)
        keys = sorted(groups); draws = {d: [] for d in diffs}
        for _ in range(n_boot):
            pick = rng.integers(0, len(keys), len(keys))
            idx = np.array([i for k in pick for i in groups[keys[k]]])
            agg = e8_aggregate(pp, idx, K)
            for d in diffs:
                draws[d].append(agg[d])
        for d in diffs:
            x = np.array(draws[d])
            res[d + "_ci"] = [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
            res[d + "_p"] = float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))
        res["selection_by_n"] = {str(k): v for k, v in res["selection_by_n"].items()}
        out[vname] = res
    out["note"] = ("The regimes coincide if every difference's interval contains 0. "
                   "Direction is not predicted by the theory; only that they differ.")
    return out


def stage_e5(cfg, rows, pub):
    """E5 -- controls that protect the analysis from itself. Diagnostic, uncorrected.

    CAP SWEEP      E4 at K = 3, 5, 10 by truncating the log. The capped identity
                   should hold at every K; the K = inf form (1 - precision) used
                   as if there were no cap should drift away as K shrinks.
    NEGATIVE CTRL  A check that almost never accepts a wrong answer must forfeit
                   almost nothing. No logged check is like that (even v2 accepts
                   ~71% of wrong answers), but the judges' continuous score lets
                   us build one: raise the accept threshold and alpha falls to ~0.
                   Measured withdrawal must fall with it and track the identity.
    PLACEBO        Shuffle each task's accept bits across its attempts, cutting
                   them loose from correctness, so eta = alpha. The verifier must
                   then come out UNIDENTIFIED -- the margin eta - alpha has an
                   interval containing 0 -- for every check. (The exact-equality
                   guard in deconfound_difficulty would not catch this: estimated
                   rates are never exactly equal. The interval is the real guard.)
    """
    S = cfg["analysis"]["strata"]
    nc = cfg["analysis"]["null_calibration"]
    bs = cfg["analysis"]["bootstrap"]
    pairs, corr, checks, key = _crossed_inputs(cfg, rows)
    out = {"n_pairs": len(pairs)}

    split = cfg["analysis"].get("e4_split", "halves")
    other = "same" if split == "halves" else "halves"
    sweep, sweep_other = {}, {}
    for k in (3, 5, 10):
        for sp, dest in ((split, sweep), (other, sweep_other)):
            obs = e4_endpoints(e4_cells(corr, checks, S, k, key, "perpair", sp))
            nul = e4_null_permutation(corr, checks, S, k, key, n_sim=nc["simulations"],
                                      seed=nc["seed"], estimator="perpair", split=sp)
            lim = e4_endpoints(e4_cells(corr, checks, S, k, key, "limit", sp))
            lo, hi = nul["paired_diff_null_ci"]
            dest[str(k)] = {"paired_diff": obs["paired_diff"], "null_ci": [lo, hi],
                            "consistent": bool(lo <= obs["paired_diff"] <= hi),
                            "paired_diff_if_cap_ignored": lim["paired_diff"]}
    out["cap_sweep"] = sweep
    out["cap_sweep_split"] = split
    out["cap_sweep_other_split"] = {"split": other, **sweep_other}

    by = defaultdict(dict)
    for r in rows:
        by[(r["agent"], r["task"])][r["attempt"]] = r
    K = cfg["analysis"]["persistence_limit"]
    neg = {}
    for j in ("v4", "v5"):
        score = np.array([[float(by[k][a]["judge_scores"][j]) for a in sorted(by[k])[:K]]
                          for k in pairs])
        rowsj = []
        for t in (50, 60, 70, 80, 90):
            acc = score >= t
            wrong = ~corr
            alpha = float(acc[wrong].sum() / wrong.sum())
            eta = float(acc[corr].sum() / corr.sum())
            real = _replay_many(acc, K).sum(); ref = _replay_many(acc & corr, K).sum()
            eq = expected_attempts_unbiased(acc.sum(1), K, K).sum()
            er = expected_attempts_unbiased((acc & corr).sum(1), K, K).sum()
            rowsj.append({"threshold": t, "alpha": alpha, "eta": eta,
                          "withdrawal_measured": float(1 - real / ref),
                          "withdrawal_predicted": float(1 - eq / er)})
        neg[j] = rowsj
    out["negative_control"] = neg

    # The margin has to be taken WITHIN tasks. Pooled over tasks, accept and
    # correct stay correlated even after the shuffle -- easy tasks both succeed
    # and get accepted more -- so a pooled margin measures the portfolio as much
    # as the verifier. A first version of this placebo used the pooled margin
    # and "failed" (+0.10 to +0.14) for exactly that reason. The within-task
    # margin is a Mantel-Haenszel risk difference over tasks with both correct
    # and wrong attempts, weight n_c * n_w / (n_c + n_w).
    rng = np.random.default_rng(nc["seed"])
    task_of = np.array([t for (_, t) in pairs])

    def within_margin(idx, a_):
        idx = np.asarray(idx)
        num = den = 0.0
        for t in np.unique(task_of[idx]):
            m = idx[task_of[idx] == t]
            c_, x_ = corr[m].ravel(), a_[m].ravel()
            nc_, nw_ = c_.sum(), (~c_).sum()
            if nc_ == 0 or nw_ == 0:
                continue
            w = nc_ * nw_ / (nc_ + nw_)
            num += w * (x_[c_].mean() - x_[~c_].mean()); den += w
        return float(num / den) if den else float("nan")

    # Many shuffles, not one: a single realisation flags one check in five by
    # chance alone at the 5% level. The placebo passes when the within-task
    # margin is centred on zero across shuffles; the same shuffles are then the
    # null the real margin is tested against.
    plac, real_within = {}, {}
    nb = min(bs["resamples"], 2000)
    R = 200
    everything = np.arange(len(pairs))
    groups = [np.where(task_of == t)[0] for t in np.unique(task_of)]
    for v, acc in checks.items():
        null = []
        for _ in range(R):
            sh = acc.copy()
            for m in groups:
                flat = sh[m].ravel(); rng.shuffle(flat); sh[m] = flat.reshape(len(m), -1)
            null.append(within_margin(everything, sh))
        null = np.array(null)
        real = within_margin(everything, acc)
        plac[v] = {"shuffles": R, "within_margin_mean": float(null.mean()),
                   "within_margin_sd": float(null.std()),
                   "centred_on_zero": bool(abs(null.mean()) < 2 * null.std() / np.sqrt(R) + 0.005)}
        _, lo, hi = cluster_bootstrap(pairs, pub, lambda i, a_=acc: within_margin(i, a_), nb, bs["seed"])
        real_within[v] = {"within_task_margin": real, "ci": [lo, hi],
                          "pooled_margin": float(acc[corr].mean() - acc[~corr].mean()),
                          "permutation_p": float((np.sum(null >= real) + 1) / (R + 1)),
                          "identified_within_task": bool(not (lo <= 0 <= hi))}
    out["shuffle_placebo"] = plac
    out["placebo_passes"] = all(d["centred_on_zero"] for d in plac.values())
    out["real_within_task_margin"] = real_within
    return out


def stage_e4table(cfg, rows, pub):
    """Table 3 of the paper, every cell: E4 per check and under two robustness
    settings, each with the observed paired difference, a publication-clustered
    95% interval on it, the permutation-null interval, and the OLS slope with
    its own null interval.

    stage_e4 reports the pooled verdict. The pre-registered table also asks for
    a row per check, so that no verdict rests on one operating point, a row for
    the same-attempt stratifier whose bias the design discusses, and one for the
    K = 3 cap. Same pairs, key, estimator, null and seeds as stage_e4 and
    stage_e5, so the pooled row and the K = 3 row must reproduce e4.json and
    e5.json; the result records whether they do rather than assuming it.

    A check's row is its own five cells of the pooled table, and its null is the
    same permutations restricted to them (the permutations depend only on the
    seed and the log's shape), so the check rows average to the pooled row,
    observed and draw by draw. That is recorded too.
    """
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    bs = cfg["analysis"]["bootstrap"]
    nc = cfg["analysis"]["null_calibration"]
    est = cfg["analysis"].get("e4_estimator", "perpair")
    if cfg["analysis"].get("e4_null", "permutation") != "permutation":
        raise SystemExit("e4table reproduces the permutation null of stage_e4 only")
    pairs, corr, checks, key = _crossed_inputs(cfg, rows)
    same_cfg = dict(cfg, analysis=dict(cfg["analysis"], stratifier="same_attempt"))
    key_same = stratifier(same_cfg, rows, pairs, K)
    split = cfg["analysis"].get("e4_split", "halves")
    other = "same" if split == "halves" else "halves"

    def row(chk, k, cap, split=split):
        obs = e4_endpoints(e4_cells(corr, chk, S, cap, k, est, split))
        nul = e4_null_permutation(corr, chk, S, cap, k, n_sim=nc["simulations"],
                                  seed=nc["seed"], estimator=est, return_draws=True,
                                  split=split)

        def stat(idx):
            sub = {v: a[idx] for v, a in chk.items()}
            return e4_endpoints(e4_cells(corr[idx], sub, S, cap, k[idx], est, split)).get(
                "paired_diff", float("nan"))

        _, lo, hi = cluster_bootstrap(pairs, pub, stat, bs["resamples"], bs["seed"])
        sl = np.asarray(nul["ols_slope_draws"])
        nlo, nhi = nul["paired_diff_null_ci"]
        slo, shi = float(np.quantile(sl, 0.025)), float(np.quantile(sl, 0.975))
        return {"n_cells": obs["n_cells"],
                "paired_diff": obs["paired_diff"], "paired_diff_ci": [lo, hi],
                "null_ci": [nlo, nhi],
                "consistent_with_null": bool(nlo <= obs["paired_diff"] <= nhi),
                "ols_slope": obs["ols_slope"], "ols_slope_null_ci": [slo, shi],
                "slope_consistent_with_null": bool(slo <= obs["ols_slope"] <= shi),
                "mde_paired_diff_80pct": nul["mde_paired_diff_80pct"],
                "_draws": np.asarray(nul["paired_diff_draws"])}

    pooled = row(checks, key, K)
    per = {v: row({v: checks[v]}, key, K) for v in checks}
    out = {"n_pairs": len(pairs), "strata": S, "cap": K, "estimator": est,
           "split": split,
           "null": "within_pair_permutation", "n_sim": nc["simulations"],
           "interval": f"publication-clustered bootstrap, {bs['resamples']} resamples",
           "pooled": pooled, "per_check": per,
           "pooled_other_split": {"split": other, **row(checks, key, K, split=other)},
           "same_attempt_stratifier": row(checks, key_same, K),
           "cap_3": row(checks, key, 3),
           # The design text also promises leave-one-check-out (the runbook's
           # companion to stage_e4's leave-one-agent-out): the pooled row with
           # each check removed in turn.
           "leave_one_check_out": {v: row({u: a for u, a in checks.items() if u != v}, key, K)
                                   for v in checks}}

    # The check rows are the pooled cells split by check, under the same
    # permutations; if no cell was dropped anywhere they average to the pooled row.
    draws = [r["_draws"] for r in per.values()]
    same_len = len({len(d) for d in draws} | {len(pooled["_draws"])}) == 1
    out["check_rows_average_to_pooled"] = bool(
        np.isclose(np.mean([r["paired_diff"] for r in per.values()]), pooled["paired_diff"])
        and same_len and np.allclose(np.mean(draws, axis=0), pooled["_draws"]))

    rd = cfg["outputs"]["results_dir"]
    try:
        e4 = json.load(open(os.path.join(rd, "e4.json")))
        out["pooled_matches_e4_json"] = bool(
            np.isclose(e4["observed"]["paired_diff"], pooled["paired_diff"])
            and np.isclose(e4["observed"]["ols_slope"], pooled["ols_slope"])
            and np.allclose(e4["null"]["paired_diff_null_ci"], pooled["null_ci"]))
    except (OSError, KeyError):
        out["pooled_matches_e4_json"] = None
    try:
        e5 = json.load(open(os.path.join(rd, "e5.json")))["cap_sweep"]["3"]
        out["cap_3_matches_e5_json"] = bool(
            np.isclose(e5["paired_diff"], out["cap_3"]["paired_diff"])
            and np.allclose(e5["null_ci"], out["cap_3"]["null_ci"]))
    except (OSError, KeyError):
        out["cap_3_matches_e5_json"] = None
    for r in [pooled, out["same_attempt_stratifier"], out["cap_3"], *per.values(),
              *out["leave_one_check_out"].values(), out["pooled_other_split"]]:
        r.pop("_draws")
    return out


def stage_robust89(cfg, rows, pub):
    """Every confirmatory result again on the tasks whose reference solution runs
    in our container (the manifest's goldcheck). If a result moves when the 13
    tasks the container cannot reproduce are dropped, the environment was
    carrying it."""
    import json as _json
    man = _json.load(open(os.path.join(os.path.dirname(cfg["logging"]["out"]), "e1_manifest.json")))
    fails = set(str(t) for t in man["goldcheck"]["reference_fails"])
    sub = [r for r in rows if str(r["task"]) not in fails]
    out = {"tasks_dropped": sorted(fails, key=int), "attempts_kept": len(sub),
           "tasks_kept": len({r["task"] for r in sub})}
    e4 = stage_e4(cfg, sub, pub)
    out["e4"] = {"paired_diff": e4["observed"]["paired_diff"],
                 "null_ci": e4["null"]["paired_diff_null_ci"],
                 "consistent": e4["consistent_with_null"],
                 "split": e4.get("split"),
                 "verdict_stable_across_agents": e4.get("verdict_stable_across_agents")}
    if "other_split" in e4:
        o = e4["other_split"]
        out["e4"]["other_split"] = {"split": o["split"], "paired_diff": o["observed"].get("paired_diff"),
                                    "null_ci": o["null_ci"], "consistent": o["consistent_with_null"]}
    e4b = stage_e4b(cfg, sub, pub)
    out["e4b"] = {v: {"slope_measured": e4b[v]["slope_measured"],
                      "slope_measured_ci": e4b[v]["slope_measured_ci"],
                      "slope_ship_err_ci": e4b[v]["slope_ship_err_ci"],
                      "regressive": e4b[v]["regressive_measured"]}
                  for v in e4b if isinstance(e4b[v], dict) and "slope_measured" in e4b[v]}
    e4c = stage_e4c(cfg, sub, pub)
    out["e4c"] = {v: {"flat": e4c[v]["flat"], "yield_consistent": e4c[v]["yield_consistent"]}
                  for v in e4c if isinstance(e4c[v], dict) and "flat" in e4c[v]}
    e6 = stage_e6(cfg, sub, pub)
    out["e6"] = {"same": [e6["v4_judge_same_family"]["corr_alpha_vs_hardness"], e6["v4_judge_same_family"]["corr_ci"]],
                 "cross": [e6["v5_judge_cross_family"]["corr_alpha_vs_hardness"], e6["v5_judge_cross_family"]["corr_ci"]],
                 "diff": [e6["same_minus_cross"]["corr"], e6["same_minus_cross"]["corr_ci"]]}
    e8 = stage_e8(cfg, sub, pub)
    out["e8"] = {v: {"diff_yield": [e8[v]["diff_yield"], e8[v]["diff_yield_ci"]],
                     "diff_precision_thresholded": [e8[v]["diff_precision_thresholded"],
                                                    e8[v]["diff_precision_thresholded_ci"]]}
                 for v in ("v4_judge_same_family", "v5_judge_cross_family")}
    return out


def _e3_pairs(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["agent"], str(r["task"]))][r["attempt"]] = r
    agents = sorted({a for a, _ in by}); tasks = sorted({t for _, t in by}, key=int)
    return agents, tasks, by


def _e3_team_arrays(rows, v, K):
    """(agent, task) -> K correctness bits and K replay accept bits for check v.

    A judge reply we could not read (5 of 4 080 for v4, 3 for v5) is replayed as
    "not accepted": a real team whose judge returns garbage does not close the
    task on it. Replay semantics, not an imputed label -- E4/E6 drop those pairs
    instead.
    """
    agents, tasks, by = _e3_pairs(rows)
    C, A = {}, {}
    for a in agents:
        for t in tasks:
            recs = [by[(a, t)][j] for j in sorted(by[(a, t)])[:K]]
            bits = [x["verifiers"].get(v) for x in recs]
            if any(b is None for b in bits) or len(recs) < K:
                bits = [bool(b) if b is not None else False for b in bits] + [False] * (K - len(recs))
            C[(a, t)] = np.array([bool(x["correct"]) for x in recs] + [False] * (K - len(recs)))
            A[(a, t)] = np.array([bool(b) for b in bits])
    return agents, tasks, C, A


def _e3_costs(rows, v, K):
    """(agent, task) -> dollars per logged attempt under check v: the solver's
    spend plus the check's (a judge call for v4, v5 and v6 = v2 OR v5; nothing
    for v1 and v2). The paper prices checking at zero; this is the price."""
    src = {"v4": "v4", "v5": "v5", "v6": "v5"}.get(v[:2])
    agents, tasks, by = _e3_pairs(rows)
    out = {}
    for a in agents:
        for t in tasks:
            recs = [by[(a, t)][j] for j in sorted(by[(a, t)])[:K]]
            c = [float((x.get("cost") or {}).get("solver_usd") or 0.0)
                 + (float((x.get("cost") or {}).get(f"{src}_usd") or 0.0) if src else 0.0) for x in recs]
            out[(a, t)] = np.array(c + [0.0] * (K - len(c)))
    return out


def _e3_crossfit_rates(C, A, agents, tasks, pub):
    """Global (eta, alpha) per publication, estimated with that publication held out."""
    rate = {}
    for P in sorted({pub[t] for t in tasks}):
        cc = np.concatenate([C[(a, t)] for a in agents for t in tasks if pub[t] != P])
        aa = np.concatenate([A[(a, t)] for a in agents for t in tasks if pub[t] != P])
        rate[P] = (aa[cc].mean(), aa[~cc].mean())
    return rate


def _e3_index_scores(a, task_list, C, A, rate, pub, agents):
    """Team a's label-free q_hat (other agents' accepts), r_hat and the oracle r."""
    acc = np.array([A[(a, t)] for t in task_list]); cor = np.array([C[(a, t)] for t in task_list])
    q = np.array([np.mean([A[(o, t)].mean() for o in agents if o != a]) for t in task_list])
    eta = np.array([rate[pub[t]][0] for t in task_list]); alp = np.array([rate[pub[t]][1] for t in task_list])
    with np.errstate(invalid="ignore", divide="ignore"):
        p_hat = np.clip(np.where(eta > alp, (q - alp) / (eta - alp), 0.0), 0, 1)
    return q, p_hat * eta, (acc & cor).mean(1)


def _index_r_order(r_hat, q):
    """Service order for INDEX(r_hat): descending r_hat, ties on descending q_hat.

    A task whose q_hat falls below alpha gets p_hat clipped to 0, so r_hat ties
    across many tasks that q_hat still tells apart. The clip is right for a
    probability and wrong for a ranking. Remaining exact ties keep task order.
    """
    return np.lexsort((-np.asarray(q), -np.asarray(r_hat)))


def stage_e3(cfg, rows, pub):
    """E3 -- allocation, a SANITY CHECK and not the finding (runbook, paper).

    Each agent is a team with a total attempt budget over its 102 tasks, stop on
    accept, replayed on its own logged attempts. Policies:
      UNIFORM        the benchmark protocol: same cap for every task, round robin
      ADAPTIVE       label-free: caps proportional to 1/q_hat, round robin
      INDEX(q_hat)   serve tasks in descending accept rate, no cap
      INDEX(r_hat)   descending p_hat*eta_hat, p_hat deconfounded from q_hat with
                     eta/alpha CROSS-FITTED on the other publications
      ORACLE(r)      descending true p*eta from gold labels -- a ceiling, not a policy

    q_hat for a team's task comes from the OTHER three agents' accepts on that
    task, so the attempts that rank a task are never the ones replayed on it.
    With one eta and one alpha per check, p_hat is a monotone function of q_hat,
    so INDEX(r_hat) orders tasks exactly as INDEX(q_hat) does except where the
    held-out rates differ by publication; the deconfounding cannot matter
    without per-task rates, which are not available label-free.

    p_hat is clipped at 0 when q_hat < alpha, and under the judges that ties
    45-50 of 102 tasks at r_hat = 0. Until 22 Sep those ties fell back to task-id
    order, which threw away the q_hat ranking in the bottom half and cost
    INDEX(r_hat) about 8 points of yield against INDEX(q_hat) (v4 +15 vs +23).
    Ties now break on q_hat, which is what "monotone in q_hat" above requires.
    """
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    ladder = (1, 2, 3, 5)
    primary_b = 3
    names = ("UNIFORM", "ADAPTIVE", "INDEX_q", "INDEX_r", "ORACLE_r")
    agents, tasks, _ = _e3_pairs(rows)
    out = {"budget_per_task_ladder": list(ladder), "primary_budget_per_task": primary_b,
           "teams": agents, "tasks": len(tasks)}

    for v in cfg["verifiers"]["enabled"]:
        _, _, C, A = _e3_team_arrays(rows, v, K)
        rate = _e3_crossfit_rates(C, A, agents, tasks, pub)

        USD = _e3_costs(rows, v, K)

        def run_team(a, task_list, B, usd=False):
            T = len(task_list)
            cor = np.array([C[(a, t)] for t in task_list]); acc = np.array([A[(a, t)] for t in task_list])
            q, r_hat, r_true = _e3_index_scores(a, task_list, C, A, rate, pub, agents)
            budget = B * T
            cost = None
            if usd:
                # the same B attempts per task, paid in this team's average dollars
                # per attempt; policies are unchanged, only the unit of the budget
                cost = np.array([USD[(a, t)] for t in task_list])
                budget = B * T * float(cost.mean())
            inf = np.full(T, np.inf)
            k = max(1, B)
            w = 1.0 / np.maximum(q, 0.02)
            ad = np.maximum(1, np.floor(B * T * w / w.sum()))
            res = {
                "UNIFORM": e3_replay(cor, acc, np.arange(T), np.full(T, float(k)), "roundrobin", budget, K, cost),
                "ADAPTIVE": e3_replay(cor, acc, np.arange(T), ad, "roundrobin", budget, K, cost),
                "INDEX_q": e3_replay(cor, acc, np.argsort(-q, kind="stable"), inf, "priority", budget, K, cost),
                "INDEX_r": e3_replay(cor, acc, _index_r_order(r_hat, q), inf, "priority", budget, K, cost),
                "ORACLE_r": e3_replay(cor, acc, np.argsort(-r_true, kind="stable"), inf, "priority", budget, K, cost),
            }
            return res

        def totals(task_list, B, usd=False):
            agg = {n: {"yield": 0, "shipped": 0, "truncated": 0, "tasks": 0} for n in names}
            for a in agents:
                for n, d in run_team(a, task_list, B, usd).items():
                    for key in agg[n]:
                        agg[n][key] += d[key]
            for n in names:
                g = agg[n]
                g["precision"] = g["yield"] / g["shipped"] if g["shipped"] else float("nan")
                g["coverage"] = g["shipped"] / g["tasks"]
                g["truncation_rate"] = g["truncated"] / g["tasks"]
            return agg

        def ladder_with_ci(usd):
            res_v = {}
            for B in ladder:
                res_v[str(B)] = totals(tasks, B, usd)
            # publication-clustered bootstrap of delta-yield vs UNIFORM at the primary budget
            rng = np.random.default_rng(bs["seed"])
            groups = defaultdict(list)
            for t in tasks:
                groups[pub[t]].append(t)
            keys = sorted(groups)
            draws = {n: [] for n in names if n != "UNIFORM"}
            for _ in range(min(bs["resamples"], 300)):
                pick = rng.integers(0, len(keys), len(keys))
                tl = [t for kk in pick for t in groups[keys[kk]]]
                agg = totals(tl, primary_b, usd)
                for n in draws:
                    draws[n].append(agg[n]["yield"] - agg["UNIFORM"]["yield"])
            prim = res_v[str(primary_b)]
            for n, xs in draws.items():
                xs = np.array(xs)
                prim[n]["delta_yield"] = prim[n]["yield"] - prim["UNIFORM"]["yield"]
                prim[n]["delta_yield_ci"] = [float(np.quantile(xs, .025)), float(np.quantile(xs, .975))]
                prim[n]["delta_yield_p"] = float(min(1.0, 2 * min((xs <= 0).mean(), (xs >= 0).mean())))
            return res_v

        out[v] = ladder_with_ci(False)
        # The paper prices checking at zero; the judges are not free. Same ladder
        # with the budget in dollars (solver + check), B attempts per task at the
        # team's mean price per attempt. Policies do not see prices.
        out.setdefault("usd_budget", {})[v] = ladder_with_ci(True)
        out["usd_budget"][v]["usd_per_attempt"] = float(np.mean([USD[k].mean() for k in USD]))
    return out


def stage_e6(cfg, rows, pub):
    """Correlated verification (P3): same-family vs cross-family judge.

    P3 predicts that a same-family judge false-accepts most where the solver is
    weakest -- positive Cov(alpha_t, 1-p_t) -- and so has lower attempt-pooled
    precision than a cross-family judge at matched mean alpha.

    Every quantity carries a publication-clustered bootstrap interval; a sign
    without an interval says nothing. The per-pair correlation estimator was
    checked on planted logs with the measured heterogeneity: it returns the
    planted sign 60/60 each way and ~0 (sd ~0.07) under independence, so a
    number here is a measurement and not an artefact of estimating from ten
    attempts.

    Attempt-pooled precision, which is the quantity Proposition 4 is about, is
    computed from counts -- accepted-and-correct over accepted, over every
    attempt -- so it needs no per-pair eta and cannot go NaN on pairs that never
    produced a correct attempt (it did, 182 of 408 pairs are 0/10).
    """
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    same, cross = "v4_judge_same_family", "v5_judge_cross_family"

    # a common pair set, so the comparison is on identical pairs
    arr = {v: as_arrays(rows, v, K) for v in (same, cross)}
    common = sorted(set(arr[same][0]) & set(arr[cross][0]))
    pos = {v: {k: i for i, k in enumerate(arr[v][0])} for v in (same, cross)}
    corr = arr[same][1][[pos[same][k] for k in common]]
    acc = {v: arr[v][2][[pos[v][k] for k in common]] for v in (same, cross)}

    def cov_corr(idx, v):
        c, a = corr[idx], acc[v][idx]
        p_t = c.mean(1)
        wrong = (~c).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_t = np.where(wrong > 0, (a & ~c).sum(1) / wrong, np.nan)
        ok = np.isfinite(a_t)
        return verifier_correlation(p_t[ok], a_t[ok])

    def pooled_prec(idx, v):
        c, a = corr[idx], acc[v][idx]
        return float((a & c).sum() / a.sum()) if a.sum() else float("nan")

    def mean_alpha(idx, v):
        c, a = corr[idx], acc[v][idx]
        return float(a[~c].mean()) if (~c).any() else float("nan")

    everything = np.arange(len(common))
    out = {"n_pairs": len(common)}
    for v in (same, cross):
        cc = cov_corr(everything, v)
        out[v] = {
            "corr_alpha_vs_hardness": cc["corr"],
            "corr_ci": list(cluster_bootstrap(common, pub, lambda i, v=v: cov_corr(i, v)["corr"],
                                              bs["resamples"], bs["seed"])[1:]),
            "corr_p": cluster_bootstrap_p(common, pub, lambda i, v=v: cov_corr(i, v)["corr"],
                                          bs["resamples"], bs["seed"])[3],
            "cov_alpha_vs_hardness": cc["cov"],
            "attempt_pooled_precision": pooled_prec(everything, v),
            "precision_ci": list(cluster_bootstrap(common, pub, lambda i, v=v: pooled_prec(i, v),
                                                   bs["resamples"], bs["seed"])[1:]),
            "mean_alpha": mean_alpha(everything, v),
        }
    diff_corr = lambda i: cov_corr(i, same)["corr"] - cov_corr(i, cross)["corr"]
    diff_prec = lambda i: pooled_prec(i, same) - pooled_prec(i, cross)
    diff_alpha = lambda i: mean_alpha(i, same) - mean_alpha(i, cross)
    out["same_minus_cross"] = {
        "corr": diff_corr(everything),
        "corr_ci": list(cluster_bootstrap_p(common, pub, diff_corr, bs["resamples"], bs["seed"])[1:3]),
        "corr_p": cluster_bootstrap_p(common, pub, diff_corr, bs["resamples"], bs["seed"])[3],
        "precision": diff_prec(everything),
        "precision_ci": list(cluster_bootstrap(common, pub, diff_prec, bs["resamples"], bs["seed"])[1:]),
        "mean_alpha": diff_alpha(everything),
        "mean_alpha_ci": list(cluster_bootstrap(common, pub, diff_alpha, bs["resamples"], bs["seed"])[1:]),
    }
    out["note"] = ("P3 predicts corr_alpha_vs_hardness > 0 for the same-family judge, and "
                   "same_minus_cross.precision < 0 at matched mean alpha. Family is one model "
                   "deep on each side, so a difference is also a difference between two "
                   "specific judges (see the D1 limitation).")
    return out


def stage_e6nf(cfg, rows, pub):
    """E6 again on the tasks whose deliverable is not a figure (38 of 102).

    On the 64 figure tasks the family comparison runs with images withheld from
    both judges, so "no family effect" could be read as two judges that cannot
    see the deliverable. On the other tasks the judge is shown the whole
    deliverable (tables, text, arrays and JSON as written), so this is the
    family comparison with nothing hidden from either judge. The judges'
    sensitivities are reported too: E6 treats precision as descriptive unless
    they agree.
    """
    K = cfg["analysis"]["persistence_limit"]
    sub = [r for r in rows if not r.get("figure_task")]
    if not sub:
        raise SystemExit("no non-figure attempts in the log")
    out = stage_e6(cfg, sub, pub)
    tasks = sorted({str(r["task"]) for r in sub}, key=int)
    out["tasks"] = len(tasks)
    out["clusters"] = len({pub[t] for t in tasks})
    for v in ("v4_judge_same_family", "v5_judge_cross_family"):
        _, c, a, _ = as_arrays(sub, v, K)
        out[v]["eta"] = float(a[c].mean()) if c.any() else float("nan")
    return out


def stage_e7(cfg, rows, pub):
    """Exchangeability: trend in correctness AND in the accept bit."""
    K = cfg["analysis"]["persistence_limit"]
    out = {}
    for field_name, getter in (("correct", lambda r: bool(r["correct"])),
                               ("accept_v2", lambda r: r["verifiers"].get("v2_schema"))):
        by = defaultdict(dict)
        for r in rows:
            by[(r["agent"], r["task"])][r["attempt"]] = r
        xs, ys = [], []
        for k in sorted(by):
            for j in sorted(by[k])[:K]:
                val = getter(by[k][j])
                if val is None:
                    continue
                xs.append(j); ys.append(float(val))
        x, y = np.array(xs, float), np.array(ys, float)
        xb, yb = x.mean(), y.mean()
        den = math.sqrt(((x - xb) ** 2).sum() * yb * (1 - yb)) if 0 < yb < 1 else 0.0
        z2 = (((x - xb) * (y - yb)).sum() / den) ** 2 if den > 0 else 0.0
        out[field_name] = {"trend_chi2_1df": float(z2),
                           "p_value": float(math.erfc(math.sqrt(max(z2, 0) / 2))),
                           "per_index_rate": [float(y[x == j].mean()) for j in range(1, K + 1)]}
    return out


def _wrong_kind(r):
    """How a wrong artifact failed, from the grader's own record."""
    fm = r.get("failure_mode")
    if fm is None:
        return "figure_differs" if r.get("figure_task") else "ran_wrong_answer"
    return fm


_VIEW_ORDER = ("csv_strings_only", "hash_only", "unreadable", "raster_unreadable",
               "raster_block_means", "image_block_means", "csv_numbers", "json_or_npy")


def _judge_view_class(view):
    """What the judge could see of an attempt's output, one label per attempt.

    The judge reads a text summary built by our harness before E1 (see the judge
    prompt file): images and rasters become 32x32 block means, CSVs keep their
    numeric columns only, most other files a hash. Where an attempt wrote several
    files, the label is the one that hides the most, in _VIEW_ORDER.
    """
    if not view:
        return "no_output"
    kinds = set()
    for ext, k, n in view:
        if ext in (".png", ".jpg", ".jpeg"):
            kinds.add("image_block_means")
        elif ext in (".tif", ".tiff"):
            kinds.add("raster_block_means" if k == "list" else "raster_unreadable")
        elif ext in (".csv", ".tsv"):
            kinds.add("csv_numbers" if n > 0 else "csv_strings_only")
        elif k in ("hash", "unreadable"):
            kinds.add(k if k == "unreadable" else "hash_only")
        else:
            kinds.add("json_or_npy")
    return next(c for c in _VIEW_ORDER if c in kinds)


def _e9_by_judge_view(cfg, rows):
    """Judge accept rates split by what the judge's output summary could show.

    Reads results/e9_judge_views.json (a read-only scan of the saved artifacts).
    Descriptive and post hoc: the split was chosen after E9's first examples
    showed correct work rejected where the summary hid it.
    """
    path = os.path.join(cfg["outputs"]["results_dir"], "e9_judge_views.json")
    if not os.path.exists(path):
        return {"missing": path}
    views = json.load(open(path))["views"]
    out = {}
    for r in rows:
        c = _judge_view_class(views[f"{r['agent']}|{r['task']}|{r['attempt']}"])
        d = out.setdefault(c, {"n": 0, "correct": 0, "tasks": set()})
        d["n"] += 1; d["correct"] += int(r["correct"]); d["tasks"].add(str(r["task"]))
        for v, sv in (("v4_judge_same_family", "v4"), ("v5_judge_cross_family", "v5")):
            b = r["verifiers"].get(v)
            if b is None:
                continue
            side = "cor" if r["correct"] else "wr"
            d[f"{sv}_{side}"] = d.get(f"{sv}_{side}", 0) + 1
            d[f"{sv}_acc_{side}"] = d.get(f"{sv}_acc_{side}", 0) + int(b)
    for c, d in out.items():
        d["tasks"] = len(d["tasks"]); d["p"] = d["correct"] / d["n"]
        for sv in ("v4", "v5"):
            d[f"{sv}_eta"] = d[f"{sv}_acc_cor"] / d[f"{sv}_cor"] if d.get(f"{sv}_cor") else None
            d[f"{sv}_alpha"] = d[f"{sv}_acc_wr"] / d[f"{sv}_wr"] if d.get(f"{sv}_wr") else None
    return out


def stage_e9(cfg, rows, pub):
    """E9 -- qualitative: what the verifier is blind to (paper Sec. 6, runbook 9).

    This stage SELECTS; a person categorises. Both samples are drawn by a fixed
    seed, so which examples the paper shows is not chosen after reading them.

      accepted_wrong   artifacts a judge accepted and the grader failed, the
                       same number per judge, one per task across the whole
                       sample, spread evenly over the four agents.
      abandoned_first  the tasks the budget drops first: the bottom of
                       INDEX(r_hat)'s service order under the self-verifier, the
                       order in which a shrinking E3 budget stops serving tasks,
                       averaged over the four teams. Per-agent success and the
                       judge's accept rates on correct and on wrong attempts say
                       whether dropping a task was right (nobody solves it) or
                       the judge was blind to correct work.

    `population` is what the examples are drawn from: every accepted-but-wrong
    artifact by how the grader saw it fail, so 20 examples can be read against
    the several hundred behind them.
    """
    K = cfg["analysis"]["persistence_limit"]
    e9 = cfg["analysis"]["e9"]
    rng = np.random.default_rng(e9["seed"])
    agents, tasks, by = _e3_pairs(rows)
    kinds = ("ran_wrong_answer", "figure_differs", "eval_script_raised",
             "no_output_file", "program_crashed", "timeout")
    short = {"v1_executes": "v1", "v2_schema": "v2", "v4_judge_same_family": "v4",
             "v5_judge_cross_family": "v5", "v6_schema_or_cross": "v6"}

    population = {}
    wrong = [r for r in rows if not r["correct"]]
    population["all_wrong"] = {"n": len(wrong),
                               "by_kind": {k: sum(_wrong_kind(r) == k for r in wrong) for k in kinds}}
    for v in cfg["verifiers"]["enabled"]:
        aw = [r for r in wrong if r["verifiers"].get(v) is True]
        d = {"n": len(aw), "share_of_wrong": len(aw) / len(wrong),
             "by_kind": {k: sum(_wrong_kind(r) == k for r in aw) for k in kinds}}
        # how often a kind of wrong artifact gets through: accepted / all of that kind
        d["accept_rate_by_kind"] = {
            k: (d["by_kind"][k] / population["all_wrong"]["by_kind"][k]
                if population["all_wrong"]["by_kind"][k] else None) for k in kinds}
        if v in e9["judges"]:
            sv = short[v]
            ok = [r for r in rows if r["correct"] and r["verifiers"].get(v) is True]
            d["median_score_accepted_wrong"] = float(np.median([r["judge_scores"][sv] for r in aw]))
            d["median_score_accepted_correct"] = float(np.median([r["judge_scores"][sv] for r in ok]))
            other = [j for j in e9["judges"] if j != v][0]
            d["other_judge_also_accepted"] = sum(r["verifiers"].get(other) is True for r in aw)
        population[short[v]] = d

    # ---- sample A: accepted but wrong -------------------------------------
    per = e9["accepted_wrong_per_judge"]
    used_tasks = set()
    picked = []
    for ji, v in enumerate(e9["judges"]):
        base, extra = divmod(per, len(agents))
        # the agents that get one extra rotate with the judge, so the whole
        # sample stays balanced across agents
        quota = {a: base + (1 if (i - ji * extra) % len(agents) < extra else 0)
                 for i, a in enumerate(agents)}
        pool = [r for r in wrong if r["verifiers"].get(v) is True]
        for i in rng.permutation(len(pool)):
            r = pool[i]
            if quota[r["agent"]] > 0 and str(r["task"]) not in used_tasks:
                quota[r["agent"]] -= 1
                used_tasks.add(str(r["task"]))
                picked.append({"judge": short[v], "agent": r["agent"], "task": str(r["task"]),
                               "attempt": r["attempt"], "domain": r["domain"],
                               "figure_task": r["figure_task"], "kind": _wrong_kind(r),
                               "judge_scores": r["judge_scores"],
                               "accepted_by": sorted(short[c] for c in cfg["verifiers"]["enabled"]
                                                     if r["verifiers"].get(c) is True),
                               "eval_error_head": (r.get("eval_error") or "")[:300],
                               "artifact": os.path.basename(r["artifact_dir"].rstrip("/"))})
        if any(q > 0 for q in quota.values()):
            raise SystemExit(f"E9: could not fill the {v} quota {quota}")

    # ---- sample B: abandoned first -----------------------------------------
    v = e9["abandon_check"]
    _, _, C, A = _e3_team_arrays(rows, v, K)
    rate = _e3_crossfit_rates(C, A, agents, tasks, pub)
    B = 3
    rank = defaultdict(list); served = defaultdict(int)
    # Tasks no label-free signal separates (q_hat = 0 for about 20 of them) are
    # ordered by a seeded draw, not by task id: ids run by domain, and the
    # examples should not be picked by where a task sits in the benchmark.
    tie = np.random.default_rng([e9["seed"], 1]).random(len(tasks))
    for a in agents:
        q, r_hat, _ = _e3_index_scores(a, tasks, C, A, rate, pub, agents)
        order = np.lexsort((tie, -q, -r_hat))
        pos = np.empty(len(tasks), int); pos[order] = np.arange(len(tasks))
        cor = np.array([C[(a, t)] for t in tasks]); acc = np.array([A[(a, t)] for t in tasks])
        used = e3_replay(cor, acc, order, np.full(len(tasks), np.inf), "priority", B * len(tasks), K)["used"]
        for i, t in enumerate(tasks):
            rank[t].append(int(pos[i]))
            served[t] += int(used[i] > 0)
    mean_rank = {t: float(np.mean(rank[t])) for t in tasks}
    bottom = sorted(tasks, key=lambda t: -mean_rank[t])[:e9["abandoned_tasks"]]
    abandoned = []
    for t in bottom:
        recs = [by[(a, t)][j] for a in agents for j in sorted(by[(a, t)])[:K]]
        cor = np.array([r["correct"] for r in recs])
        acc = np.array([r["verifiers"].get(v) is True for r in recs])
        rej_correct = [r for r in recs if r["correct"] and r["verifiers"].get(v) is False]
        example = (rej_correct[int(rng.integers(len(rej_correct)))] if rej_correct
                   else recs[int(rng.integers(len(recs)))])
        abandoned.append({
            "task": t, "domain": recs[0]["domain"], "figure_task": recs[0]["figure_task"],
            "mean_index_rank": mean_rank[t], "teams_serving_at_budget_3": served[t],
            "p_by_agent": {a: float(np.mean(C[(a, t)])) for a in agents},
            "agents_ever_correct": int(sum(C[(a, t)].any() for a in agents)),
            "accept_rate": float(acc.mean()),
            "eta_t": float(acc[cor].mean()) if cor.any() else None,
            "alpha_t": float(acc[~cor].mean()) if (~cor).any() else None,
            "correct_but_rejected": len(rej_correct),
            "wrong_kinds": {k: sum(_wrong_kind(r) == k for r in recs if not r["correct"]) for k in kinds},
            "example": {"agent": example["agent"], "attempt": example["attempt"],
                        "correct": example["correct"],
                        "artifact": os.path.basename(example["artifact_dir"].rstrip("/"))},
        })
    ranks_all = np.array([mean_rank[t] for t in tasks])
    p_all = np.array([np.mean([C[(a, t)].mean() for a in agents]) for t in tasks])
    by_view = _e9_by_judge_view(cfg, rows)
    return {"population": population, "by_judge_view": by_view,
            "accepted_wrong": picked, "abandoned_first": abandoned,
            "abandon_check": short[v],
            "abandoned_mean_p": float(np.mean([np.mean(list(x["p_by_agent"].values())) for x in abandoned])),
            "all_tasks_mean_p": float(p_all.mean()),
            "rank_vs_p_spearman": float(np.corrcoef(
                np.argsort(np.argsort(ranks_all, kind="stable"), kind="stable"),
                np.argsort(np.argsort(p_all, kind="stable"), kind="stable"))[0, 1]),
            "note": "Selection only. Categories are written by a person against the artifacts."}


def stage_holm(cfg, rows, pub):
    """Holm across the five secondary tests (paper Sec. 6, "Multiplicity").

    E4 is the single confirmatory test; E4b, E4c, E3, E6 and E8 are corrected
    together; E5, E7, E9 are diagnostic. Reads the five result files, so run
    those stages first. One p-value per experiment:

      E4b  slope of measured (capped) withdrawal on difficulty      H0: slope = 0
      E4c  direct yield-rate test against the permutation null      H0: Lemma 4.1 holds
      E3   INDEX(r_hat) minus UNIFORM yield at 3 attempts per task  H0: no gain
      E6   same-family minus cross-family Corr(alpha_t, 1 - p_t)    H0: no difference
      E8   selection minus stop-and-ship yield, matched attempts    H0: regimes coincide

    The primary check is the same-family judge v4, the self-verifier the paper is
    about; v5 is repeated as a sensitivity row (E6 is a v4-v5 contrast either
    way). Note the direction for E4c: its H0 is the theory, so Holm there makes
    a refutation harder, not a confirmation easier -- the unadjusted p is kept.
    """
    rd = cfg["outputs"]["results_dir"]
    R = {k: json.load(open(os.path.join(rd, f"{k}.json"))) for k in ("e4b", "e4c", "e3", "e6", "e8")}
    B = str(R["e3"]["primary_budget_per_task"])
    out = {}
    for v in ("v4_judge_same_family", "v5_judge_cross_family"):
        raw = {"E4b": R["e4b"][v]["slope_measured_p"],
               "E4c": R["e4c"][v]["yield_rate_p"],
               "E3": R["e3"][v][B]["INDEX_r"]["delta_yield_p"],
               "E6": R["e6"]["same_minus_cross"]["corr_p"],
               "E8": R["e8"][v]["diff_yield_p"]}
        adj = holm(raw)
        out[v] = {k: {"p": raw[k], "p_holm": adj[k], "reject_at_05": bool(adj[k] < 0.05)} for k in raw}
        # E8 as the stage's own decision rule defines it: the regimes coincide only
        # if EVERY one of the four differences is null. One p for that is the
        # Bonferroni minimum over the four. Added 22 Sep after E11, when the
        # yield-only row above (chosen on 22 Sep, when all rows agreed) stopped
        # agreeing with the others; both are reported.
        e8 = R["e8"][v]
        four = [e8[f] for f in ("diff_yield_p", "diff_precision_p",
                                "diff_yield_thresholded_p", "diff_precision_thresholded_p")]
        raw_any = dict(raw, E8=min(1.0, 4 * min(four)))
        adj_any = holm(raw_any)
        out[v + "|E8_any_difference"] = {k: {"p": raw_any[k], "p_holm": adj_any[k],
                                              "reject_at_05": bool(adj_any[k] < 0.05)} for k in raw_any}
    out["note"] = ("E4b/E3/E8 p-values are publication-clustered bootstrap sign p's (resolution "
                   "1/resamples; E3 uses 300 resamples); E4c is a within-pair permutation p; "
                   "E6 is the bootstrap p of the v4-v5 difference.")
    return out


def stage_e10(cfg, rows, pub):
    """E10 -- re-judging E1's artifacts: what a judge sees, and who it is.

    Pre-registered in E10_PLAN.md (questions Q1-Q3, fixed before any call).
    Reads results/e10_rejudge.jsonl (assay_rejudge.py) and the E1 log. For the
    two E1 models, "R1" is E1's own verdicts; the 400-attempt retest measures
    how far a second call under the same rendering moves them.
    """
    K = cfg["analysis"]["persistence_limit"]
    S = cfg["analysis"]["strata"]
    bs = cfg["analysis"]["bootstrap"]
    e10 = cfg["analysis"]["e10"]
    nb = bs["resamples"] // 5
    fam = e10["judges"]
    new = set(e10["new_judges"])
    kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
    R = {kf(r): r for r in rows}
    keys = sorted(R, key=lambda k: (k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])))
    nonfig = [k for k in keys if not R[k]["figure_task"]]
    solver = {r["agent"]: r["judge_models"]["v4"] for r in rows}   # v4 is the solver's own model

    A = defaultdict(dict)                      # (model, rendering) -> key -> accept or None
    recs = [json.loads(l) for l in open(e10["out"])]
    for d in recs:
        A[(d["model"], d["rendering"])][d["key"]] = d["accept"]
    for r in rows:                              # E1's own verdicts
        for role, v in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
            A[(r["judge_models"][role], "E1")][kf(r)] = r["verifiers"].get(v)
    r1 = lambda m: (m, "R1") if m in new else (m, "E1")

    def comp(m):
        """Composite R2 verifier: R2 on non-figure attempts, R1 on figure ones."""
        base = A[r1(m)]
        return {k: (A[(m, "R2")].get(k) if not R[k]["figure_task"] else base.get(k)) for k in keys}

    out = {"calls": {f"{m}|{rd}": {"n": len(v), "undefined": sum(x is None for x in v.values())}
                     for (m, rd), v in sorted(A.items())}}
    man = e10["out"].replace(".jsonl", "_manifest.json")
    if os.path.exists(man):
        mm = json.load(open(man))
        out["run"] = {k: mm.get(k) for k in ("spent_usd", "failures", "stopped", "providers",
                                              "plan_sha256", "key_before", "key_after")}
    items = lambda ks: [(k.split("|")[0], k.split("|")[1]) for k in ks]

    def margin(ks, acc):
        c = np.array([R[k]["correct"] for k in ks]); a = np.array([bool(acc[k]) for k in ks])
        if not c.any() or c.all():
            return float("nan"), float("nan"), float("nan")
        return float(a[c].mean() - a[~c].mean()), float(a[c].mean()), float(a[~c].mean())

    def paired(ks, acc1, acc2):
        ks = [k for k in ks if acc1.get(k) is not None and acc2.get(k) is not None]
        d = lambda i: margin([ks[j] for j in i], acc2)[0] - margin([ks[j] for j in i], acc1)[0]
        m1, e1, a1 = margin(ks, acc1); m2, e2, a2 = margin(ks, acc2)
        _, lo, hi, p = cluster_bootstrap_p(items(ks), pub, d, nb, bs["seed"])
        flips = float(np.mean([bool(acc1[k]) != bool(acc2[k]) for k in ks]))
        return {"n": len(ks), "margin_before": m1, "margin_after": m2, "eta_before": e1, "eta_after": e2,
                "alpha_before": a1, "alpha_after": a2, "margin_change": m2 - m1,
                "margin_change_ci": [lo, hi], "margin_change_p": p, "accept_flip_rate": flips}

    # ---- Q1: seeing -------------------------------------------------------
    views = json.load(open(os.path.join(cfg["outputs"]["results_dir"], "e9_judge_views.json")))["views"]
    vclass = {k: _judge_view_class(views[k]) for k in keys}
    q1 = {}
    for m in fam:
        d = paired(nonfig, A[r1(m)], A[(m, "R2")])
        d["by_r1_view"] = {}
        for c in sorted({vclass[k] for k in nonfig}):
            ks = [k for k in nonfig if vclass[k] == c and A[r1(m)].get(k) is not None
                  and A[(m, "R2")].get(k) is not None]
            m1 = margin(ks, A[r1(m)]); m2 = margin(ks, A[(m, "R2")])
            d["by_r1_view"][c] = {"n": len(ks), "tasks": len({k.split("|")[1] for k in ks}),
                                  "eta": [m1[1], m2[1]], "alpha": [m1[2], m2[2]],
                                  "margin": [m1[0], m2[0]]}
        q1[m] = d
    retest = {}
    for m in fam:
        if m in new:
            continue
        rk = [k for k in keys if A[(m, "R1")].get(k) is not None]
        retest[m] = paired(rk, A[(m, "E1")], A[(m, "R1")])
        retest[m]["nonfigure_only"] = paired([k for k in rk if not R[k]["figure_task"]],
                                             A[(m, "E1")], A[(m, "R1")])
    out["q1_seeing"] = q1
    out["q1_retest_noise_floor"] = retest

    # ---- Q2: family --------------------------------------------------------
    ds = [m for m in fam if fam[m] == "DeepSeek"]; an = [m for m in fam if fam[m] == "Anthropic"]
    big = {"DeepSeek": next(m for m in ds if m not in new), "Anthropic": next(m for m in an if m not in new)}
    small = {"DeepSeek": next(m for m in ds if m in new), "Anthropic": next(m for m in an if m in new)}
    afam = {a: fam[solver[a]] for a in solver}

    def leniency(ks, JD, JA, side):
        ks = [k for k in ks if JD.get(k) is not None and JA.get(k) is not None
              and R[k]["correct"] == side]
        def L(i):
            sub = [ks[j] for j in i]
            g = lambda J, f: np.mean([bool(J[k]) for k in sub if afam[R[k]["agent"]] == f] or [np.nan])
            return (g(JD, "DeepSeek") - g(JA, "DeepSeek")) - (g(JD, "Anthropic") - g(JA, "Anthropic"))
        est = L(np.arange(len(ks)))
        _, lo, hi, p = cluster_bootstrap_p(items(ks), pub, L, nb, bs["seed"])
        return {"n": len(ks), "leniency": float(est), "ci": [lo, hi], "p": p}

    q2 = {"own_family_leniency": {}, "e6_style": {}}
    for level, pick in (("same_model", big), ("same_family_other_model", small)):
        JD, JA = pick["DeepSeek"], pick["Anthropic"]
        for rend, src, ks in (("R1", r1, keys), ("R2", lambda m: (m, "R2"), nonfig)):
            q2["own_family_leniency"][f"{level}|{rend}"] = {
                side_name: leniency(ks, A[src(JD)], A[src(JA)], side)
                for side_name, side in (("wrong_alpha", False), ("correct_eta", True))}

    pairs_all = sorted({(R[k]["agent"], R[k]["task"]) for k in keys})
    def pair_arrays(accf):
        C, Ac, ok = [], [], []
        for a, t in pairs_all:
            ks = [f"{a}|{t}|{j}" for j in range(1, K + 1)]
            bits = [accf(a).get(k) for k in ks]
            if any(b is None for b in bits):
                continue
            ok.append((a, t)); C.append([R[k]["correct"] for k in ks]); Ac.append([bool(b) for b in bits])
        return ok, np.array(C, bool), np.array(Ac, bool)

    def role_verifier(level, same, source):
        """E6's two roles: 'same' is the judge related to each pair's solver at
        this level, 'cross' the other family's judge of the same size."""
        pick = big if level == "same_model" else small
        def f(a):
            m = pick[afam[a]] if same else pick["Anthropic" if afam[a] == "DeepSeek" else "DeepSeek"]
            return source(m)
        return f

    for level in ("same_model", "same_family_other_model"):
        for rend in ("R1", "R2composite"):
            src = (lambda m: A[r1(m)]) if rend == "R1" else comp
            ok_s, C_s, A_s = pair_arrays(role_verifier(level, True, src))
            ok_c, C_c, A_c = pair_arrays(role_verifier(level, False, src))
            common = sorted(set(ok_s) & set(ok_c))
            ix_s = [ok_s.index(p) for p in common]; ix_c = [ok_c.index(p) for p in common]
            C = C_s[ix_s]; As = A_s[ix_s]; Ac = A_c[ix_c]

            def cc(i, Aa):
                c, a = C[i], Aa[i]
                wrong = (~c).sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    a_t = np.where(wrong > 0, (a & ~c).sum(1) / wrong, np.nan)
                okk = np.isfinite(a_t)
                return verifier_correlation(c.mean(1)[okk], a_t[okk])["corr"]
            ev = np.arange(len(common))
            _, lo_s, hi_s = cluster_bootstrap(common, pub, lambda i: cc(i, As), nb, bs["seed"])
            _, lo_c, hi_c = cluster_bootstrap(common, pub, lambda i: cc(i, Ac), nb, bs["seed"])
            _, lo_d, hi_d, p_d = cluster_bootstrap_p(common, pub, lambda i: cc(i, As) - cc(i, Ac),
                                                     nb, bs["seed"])
            q2["e6_style"][f"{level}|{rend}"] = {
                "n_pairs": len(common),
                "same_corr": cc(ev, As), "same_ci": [lo_s, hi_s],
                "cross_corr": cc(ev, Ac), "cross_ci": [lo_c, hi_c],
                "difference": cc(ev, As) - cc(ev, Ac), "difference_ci": [lo_d, hi_d], "difference_p": p_d}
    out["q2_family"] = q2

    # ---- Q3: the identity with new verifiers --------------------------------
    task_of = lambda ok: [t for _, t in ok]
    q3 = {}
    verifiers = {f"{m.split('/')[1]}|R1": (lambda m=m: (lambda a: A[(m, "R1")])) for m in new}
    verifiers.update({f"{m.split('/')[1]}|R2composite": (lambda m=m: (lambda a: comp(m))) for m in fam})
    comp_cache = {}
    for name, mk in verifiers.items():
        accf = mk()
        if name.endswith("R2composite"):
            m = next(x for x in fam if x.split("/")[1] == name.split("|")[0])
            comp_cache.setdefault(m, comp(m)); accf = (lambda a, m=m: comp_cache[m])
        ok, C, Ac = pair_arrays(accf)
        key = loao_stratifier_key(C, np.array(task_of(ok)))
        obs = e4_endpoints(e4_cells(C, {name: Ac}, S, K, key, "perpair"))
        nul = e4_null_permutation(C, {name: Ac}, S, K, key, n_sim=300, seed=bs["seed"], estimator="perpair")
        lo, hi = nul["paired_diff_null_ci"]
        prof = e4b_profile(C, {name: Ac}, key, S, K)[name]
        q3[name] = {"n_pairs": len(ok), "paired_diff": obs.get("paired_diff"), "null_ci": [lo, hi],
                    "consistent": bool(lo <= obs.get("paired_diff", np.nan) <= hi),
                    "slope_measured": prof["slope_measured"], "slope_predicted": prof["slope_predicted"],
                    "eta": float(Ac[C].mean()), "alpha": float(Ac[~C].mean())}
    out["q3_replication"] = q3
    out["note"] = ("Pre-registered in E10_PLAN.md. R1 for the E1 models is E1's own verdicts; "
                   "q1_retest_noise_floor is the same comparison between two R1 calls.")
    return out


def stage_e11(cfg, rows, pub):
    """E11 -- the two questions E11_PLAN.md fixes beyond the full re-analysis.

    Family: with both judges given identical input (condition F), does either
    model accept more of its own family's work than the other model does on the
    same attempts? Seeing: how far does showing Sonnet the images (FI) move its
    verdicts on the same attempts, against the F-retest noise floor?
    The re-analysis of E2-E9 under F and FI runs on the derived logs
    (assay_e11_derive.py) into results_e11F/ and results_e11FI/.
    """
    bs = cfg["analysis"]["bootstrap"]
    e11 = cfg["analysis"]["e11"]
    nb = bs["resamples"] // 5
    kf = lambda r: f"{r['agent']}|{r['task']}|{r['attempt']}"
    R = {kf(r): r for r in rows}
    fam = e11["judges"]
    ds = next(m for m in fam if fam[m] == "DeepSeek"); an = next(m for m in fam if fam[m] == "Anthropic")
    afam = {r["agent"]: fam[r["judge_models"]["v4"]] for r in rows}
    V = defaultdict(dict)
    recs = [json.loads(l) for l in open(e11["out"])]
    for d in recs:
        V[(d["cond"], d["model"])][d["key"]] = d["accept"]
    out = {"calls": {f"{c}|{m}": {"n": len(v), "undefined": sum(x is None for x in v.values())}
                     for (c, m), v in sorted(V.items())}}
    man = e11["out"].replace(".jsonl", "_manifest.json")
    if os.path.exists(man):
        mm = json.load(open(man))
        out["run"] = {k: mm.get(k) for k in ("spent_usd", "failures", "stopped", "providers",
                                              "plan_sha256", "key_before", "key_after")}
    items = lambda ks: [(k.split("|")[0], k.split("|")[1]) for k in ks]

    def leniency(ks, JD, JA, side):
        ks = [k for k in ks if JD.get(k) is not None and JA.get(k) is not None and R[k]["correct"] == side]
        def L(i):
            sub = [ks[j] for j in i]
            g = lambda J, f: np.mean([bool(J[k]) for k in sub if afam[R[k]["agent"]] == f] or [np.nan])
            return (g(JD, "DeepSeek") - g(JA, "DeepSeek")) - (g(JD, "Anthropic") - g(JA, "Anthropic"))
        est = L(np.arange(len(ks)))
        _, lo, hi, p = cluster_bootstrap_p(items(ks), pub, L, nb, bs["seed"])
        return {"n": len(ks), "leniency": float(est), "ci": [lo, hi], "p": p}

    keys = sorted(R)
    subsets = {"all": keys, "nonfigure": [k for k in keys if not R[k]["figure_task"]],
               "figure": [k for k in keys if R[k]["figure_task"]]}
    out["family_own_leniency_F"] = {
        name: {side_name: leniency(ks, V[("F", ds)], V[("F", an)], side)
               for side_name, side in (("wrong_alpha", False), ("correct_eta", True))}
        for name, ks in subsets.items()}

    def margin(ks, acc):
        c = np.array([R[k]["correct"] for k in ks]); a = np.array([bool(acc[k]) for k in ks])
        if not c.any() or c.all():
            return float("nan"), float("nan"), float("nan")
        return float(a[c].mean() - a[~c].mean()), float(a[c].mean()), float(a[~c].mean())

    def paired(ks, A1, A2):
        ks = [k for k in ks if A1.get(k) is not None and A2.get(k) is not None]
        d = lambda i: margin([ks[j] for j in i], A2)[0] - margin([ks[j] for j in i], A1)[0]
        m1, e1, a1 = margin(ks, A1); m2, e2, a2 = margin(ks, A2)
        _, lo, hi, p = cluster_bootstrap_p(items(ks), pub, d, nb, bs["seed"])
        return {"n": len(ks), "eta": [e1, e2], "alpha": [a1, a2], "margin": [m1, m2],
                "margin_change": m2 - m1, "margin_change_ci": [lo, hi], "margin_change_p": p,
                "accept_flip_rate": float(np.mean([bool(A1[k]) != bool(A2[k]) for k in ks]))}

    img_keys = sorted(V[("FI", an)])
    out["seeing_sonnet_FI_minus_F"] = paired(img_keys, V[("F", an)], V[("FI", an)])
    out["retest_noise_F"] = {m: paired(sorted(V[("F_retest", m)]), V[("F", m)], V[("F_retest", m)])
                             for m in fam}
    # E1's summary against the files as they are, same models and attempts
    e1 = {m: {} for m in fam}
    for r in rows:
        for role, v in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
            e1[r["judge_models"][role]][kf(r)] = r["verifiers"].get(v)
    out["summary_vs_files_F_minus_E1"] = {
        m: {name: paired(ks, e1[m], V[("F", m)]) for name, ks in subsets.items()} for m in fam}
    # Scaffold contrast WITHIN one judge model: self-debug minus direct agent on the
    # same backbone and the same tasks. E2's per_agent compares an agent with the
    # others inside a ROLE, and a role is played by different models for different
    # agents, so it mixes the agent with the judge's identity; this does not.
    # Added 22 Sep after E11 exposed the mix (not pre-registered; descriptive).
    pairs = {"DeepSeek": ("a1", "a2"), "Anthropic": ("a3", "a4")}
    srcs = {"E1": lambda m: e1[m], "F": lambda m: V[("F", m)],
            "FI": lambda m: {k: (V[("FI", m)][k] if k in V[("FI", m)] else V[("F", m)].get(k))
                             for k in keys}}

    def scaffold(acc, direct, debug, side):
        ks = [k for k in keys if R[k]["agent"] in (direct, debug) and acc.get(k) is not None
              and R[k]["correct"] == side]
        def D(i):
            sub = [ks[j] for j in i]
            num = den = 0.0
            for t in {R[k]["task"] for k in sub}:
                a = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == debug]
                b = [bool(acc[k]) for k in sub if R[k]["task"] == t and R[k]["agent"] == direct]
                if a and b:
                    w = min(len(a), len(b)); num += w * (np.mean(a) - np.mean(b)); den += w
            return num / den if den else float("nan")
        est = D(np.arange(len(ks)))
        _, lo, hi, p = cluster_bootstrap_p(items(ks), pub, D, nb, bs["seed"])
        return {"n": len(ks), "self_debug_minus_direct": float(est), "ci": [lo, hi], "p": p}

    out["scaffold_within_judge_model"] = {
        src: {m.split("/")[1]: {fam_: {"wrong_alpha": scaffold(get(m), d_, s_, False),
                                       "correct_eta": scaffold(get(m), d_, s_, True)}
                                for fam_, (d_, s_) in pairs.items()}
              for m in fam}
        for src, get in srcs.items()}
    out["note"] = ("Pre-registered in E11_PLAN.md. leniency > 0: each model accepts more of its own "
                   "family's work than the other model does on the same attempts.")
    return out


STAGES = {"e2": stage_e2, "e4": stage_e4, "e4b": stage_e4b, "e3": stage_e3, "e4c": stage_e4c, "e5": stage_e5, "e4table": stage_e4table, "e6": stage_e6, "e6nf": stage_e6nf, "e7": stage_e7, "e8": stage_e8, "robust89": stage_robust89, "e9": stage_e9, "holm": stage_holm, "e10": stage_e10, "e11": stage_e11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=list(STAGES) + ["all"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows, pub = load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    os.makedirs(cfg["outputs"]["results_dir"], exist_ok=True)
    todo = list(STAGES) if args.stage == "all" else [args.stage]
    for st in todo:
        print(f"[{st}] running on {len(rows)} logged attempts")
        res = STAGES[st](cfg, rows, pub)
        path = os.path.join(cfg["outputs"]["results_dir"], f"{st}.json")
        with open(path, "w") as fh:
            json.dump(res, fh, indent=2, default=float)
        print(f"[{st}] wrote {path}")
    print("\nNo number printed above is a paper result until you have read it, "
          "checked it against the reporting rule in Section 6, and written it in.")


if __name__ == "__main__":
    main()
