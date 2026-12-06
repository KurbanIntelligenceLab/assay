#!/usr/bin/env python3
"""
assay_v2_T32.py -- T32: forfeiture on the solved pairs, the cost of false accepts at a fixed
budget, Uniform with its leftover budget redistributed, and the per-stratum table.

    python3 code/assay_v2_T32.py            # from the supplement root, ~5 min on 8 workers

Reads only canonical inputs (results_e11FI/attempts.jsonl through configs/production/e11FI.yaml,
results_v2/T14/result.json, results_v2/T16/result.json). Writes only
results_v2/T32/{result.json, summary.md}. Imports T14 and T16 for their helpers and
never edits assay_pipeline.py, assay_metrics.py or any stored result.

Sections
  0  validation  -- T14 pooled K=10 forfeiture (v1, v4, v5) and T16 Table 3A (B = 3,
                    same-family judge, 4,000 draws, seed 16) are reproduced exactly
                    before anything new is computed; Uniform with its leftover budget
                    served round-robin equals Rotation (FEWEST) on every team.
  1  C4          -- pooled forfeiture at K = 10 on the pairs with at least one correct
                    attempt, with the T14 repository bootstrap; share of reference
                    attempts that fall on never-solved pairs.
  2  H1          -- every Table 3A policy replayed with the reference accept bits
                    (accept AND correct), ranking signals unchanged; paired bootstrap of
                    the shipments false accepts cost at the fixed budget.
  3  H9          -- per-stratum table (v1, v4, v5) from T14's stored strata_ci.
  4  N1          -- per-task lost correct shipments L(p) at the Figure 2 parameters.

Labels: paper v1/v3/v4 = data keys v1_executes / v4_judge_same_family /
v5_judge_cross_family.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import assay_pipeline as P  # noqa: E402
import assay_metrics as M  # noqa: E402
import assay_v2_T14 as T14  # noqa: E402
import assay_v2_T16 as T16  # noqa: E402

OUT = os.path.join(ROOT, "results_v2", "T32")
CONFIG = "configs/production/e11FI.yaml"
CHECKS = ("v1_executes", "v4_judge_same_family", "v5_judge_cross_family")
PAPER = {"v1_executes": "v1", "v4_judge_same_family": "v3", "v5_judge_cross_family": "v4"}
H1_VERIFIERS = ("v4_judge_same_family", "v5_judge_cross_family")
POLS = ("UNIFORM", "ADAPTIVE", "FEWEST", "INDEX_q", "ORACLE_r")
B_PER_PAIR = 3
TOL = 1e-9
WORKERS = 8

D = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- H7 replay
def uniform_redistribute(cor, acc, budget, cap3=3, cap=10):
    """Uniform at cap 3 (round robin), then the leftover budget round robin up to cap."""
    T = len(cor)
    used = np.zeros(T, int); closed = np.zeros(T, bool)
    spent = y = shipped = 0
    for lim in (cap3, cap):
        progress = True
        while spent < budget and progress:
            progress = False
            for t in range(T):
                if spent >= budget:
                    break
                if not closed[t] and used[t] < lim:
                    j = used[t]; used[t] += 1; spent += 1
                    if acc[t, j]:
                        closed[t] = True; shipped += 1; y += int(cor[t, j])
                    progress = True
    return y, shipped, spent


# ----------------------------------------------------------------------------- workers
def _init(data):
    global D
    D = data


def boot_worker(picks):
    """For each pick: yields of POLS at B = 3 under the verifier and the reference bits."""
    out = {}
    for v in H1_VERIFIERS:
        ver, ref = [], []
        for p in picks:
            ix = T16.boot_index(D, p)
            ver.append(T16.prod_all(D, v, ix, ladder=(B_PER_PAIR,), pols=POLS)[0, :, 0])
            ref.append(T16.prod_all(D, v, ix, A=D["A"][v] & D["C"], ladder=(B_PER_PAIR,),
                                    pols=POLS)[0, :, 0])
        out[v] = (np.array(ver), np.array(ref))
    return out


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    R = {"task": "T32 (solved-pair forfeiture, cost of false accepts, Uniform redistribution, strata table)", "command": "python3 code/assay_v2_T32.py",
         "status": "running", "labels": PAPER}
    cfg = P.load_config(CONFIG)
    rows, pub = P.load_log(cfg["logging"]["out"], cfg["portfolio"]["publication_map"])
    K = cfg["analysis"]["persistence_limit"]
    bs = cfg["analysis"]["bootstrap"]
    R["inputs"] = {"config": CONFIG, "log": cfg["logging"]["out"],
                   "log_sha256": sha256(cfg["logging"]["out"]),
                   "T14": sha256("results_v2/T14/result.json"),
                   "T16": sha256("results_v2/T16/result.json"),
                   "assay_pipeline": sha256("code/assay_pipeline.py"),
                   "assay_metrics": sha256("code/assay_metrics.py"),
                   "K": K, "bootstrap_C4": bs, "bootstrap_H1": {"draws": T16.N_BOOT, "seed": T16.BOOT_SEED}}
    t14 = json.load(open("results_v2/T14/result.json"))
    t16 = json.load(open("results_v2/T16/result.json"))
    val = {}

    # ---------------------------------------------------------------- C4 (+ T14 validation)
    pairs, corr, checks, key = P._crossed_inputs(cfg, rows)
    Pn = corr.shape[0]
    draws, _ = T14.boot_draws(pairs, pub, bs["resamples"], bs["seed"])
    Cn = T14.count_matrix(draws, Pn)
    solved = corr.any(1)
    c4 = {"n_pairs": int(Pn), "n_solved": int(solved.sum()), "n_never_solved": int((~solved).sum()),
          "repositories_with_solved_pair": int(len({pub[t] for (a, t), s in zip(pairs, solved) if s}))}
    vmax = 0.0
    for v in CHECKS:
        a = T14.per_pair_arrays(corr, checks[v], K)
        mf, pf, _ = T14.ratios_from_sums({q: a[q].sum() for q in a})
        mb, pb, _ = T14.ratios_from_sums({q: Cn @ a[q] for q in a})
        st = t14["M5_pooled"]["K10"][v]
        vmax = max(vmax, abs(mf - st["measured"]), abs(pf - st["predicted"]),
                   *(abs(x - y) for x, y in zip(T14.ci(mb)["ci"], st["measured_ci"])))
        am = {q: a[q] * solved for q in a}
        smf, spf, sship = T14.ratios_from_sums({q: am[q].sum() for q in am})
        smb, spb, _ = T14.ratios_from_sums({q: Cn @ am[q] for q in am})
        ref_all = Cn @ a["ref"]; ref_never = Cn @ (a["ref"] * ~solved)
        z = float((a["ref"] * ~solved).sum() / a["ref"].sum())
        never_ref = a["ref"][~solved]
        c4[v] = {"all_pairs": {"measured": float(mf), "predicted": float(pf)},
                 "solved_pairs": {"measured": float(smf), "measured_ci": T14.ci(smb)["ci"],
                                  "predicted": float(spf), "predicted_ci": T14.ci(spb)["ci"],
                                  "measured_minus_predicted": float(smf - spf),
                                  "one_minus_precision": float(sship)},
                 "reference_share_on_never_solved": z,
                 "reference_share_on_never_solved_ci": T14.ci(ref_never / ref_all)["ci"],
                 "reference_attempts_on_never_solved": float(never_ref.sum()),
                 "solved_pairs_with_no_correct_accept": int((solved & ~(checks[v] & corr).any(1)).sum())}
        assert np.all(never_ref == K), "never-solved pairs must spend the full cap under the reference"
    val["T14_pooled_K10_reproduced_max_abs_diff"] = float(vmax)
    assert vmax < TOL, vmax
    R["C4"] = c4
    print(f"[{time.time()-t0:5.0f}s] C4 done", flush=True)

    # ---------------------------------------------------------------- H1 / H7 data + validation
    d = T16.build_data(cfg, rows, pub)
    T = len(d["tasks"]); idx_all = np.arange(T)
    point = {}
    for v in H1_VERIFIERS:
        pv = T16.prod_all(d, v, idx_all, ladder=(B_PER_PAIR,), pols=POLS)[0]
        pr = T16.prod_all(d, v, idx_all, A=d["A"][v] & d["C"], ladder=(B_PER_PAIR,), pols=POLS)[0]
        point[v] = (pv, pr)
        st = t16["tables"]["PROD_logged_order"][v][str(B_PER_PAIR)]
        for pi, n in enumerate(POLS):
            assert pv[pi, 0] == st[n]["yield"], (v, n, pv[pi, 0], st[n]["yield"])
    val["T16_table2_point_yields_reproduced"] = True

    # H7: Uniform + round-robin redistribution == FEWEST, team by team
    h7 = {}
    for v in H1_VERIFIERS:
        tot = np.zeros(3)
        for i in range(len(d["agents"])):
            cor, acc = d["C"][i], d["A"][v][i]
            ur = uniform_redistribute(cor, acc, B_PER_PAIR * T)
            fw = T16.rep(cor, acc, np.arange(T), np.full(T, np.inf), "roundrobin", B_PER_PAIR * T, K)
            assert (ur[0], ur[1], ur[2]) == (fw[0], fw[1], fw[3]), (v, i, ur, fw)
            tot += ur
        h7[v] = {"yield": int(tot[0]), "shipped": int(tot[1]), "spent": int(tot[2]),
                 "equals_FEWEST_on_every_team": True}
    R["H7"] = {"result": h7, "note": ("Uniform at cap 3 served round robin, then its leftover "
               "budget served round robin up to the log's ten attempts, is the same replay as "
               "Rotation (FEWEST): the first three rounds coincide and FEWEST continues them.")}
    print(f"[{time.time()-t0:5.0f}s] H1 points and H7 done", flush=True)

    # ---------------------------------------------------------------- H1 bootstrap (paired)
    rng = np.random.default_rng(T16.BOOT_SEED)
    picks = rng.integers(0, len(d["repos"]), size=(T16.N_BOOT, len(d["repos"])))
    chunks = [picks[i:i + 25] for i in range(0, T16.N_BOOT, 25)]
    with mp.get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(d,)) as pool:
        parts = pool.map(boot_worker, chunks)
    h1 = {}
    for v in H1_VERIFIERS:
        bv = np.concatenate([p[v][0] for p in parts]); br = np.concatenate([p[v][1] for p in parts])
        pv, pr = point[v]
        st = t16["tables"]["PROD_logged_order"][v][str(B_PER_PAIR)]
        rows_v = {}
        for pi, n in enumerate(POLS):
            if n != "UNIFORM":
                ci_u = T16.ci_of(bv[:, pi] - bv[:, POLS.index("UNIFORM")])
                val[f"T16_delta_ci_{v}_{n}_max_abs_diff"] = float(max(abs(ci_u[0] - st[n]["delta_vs_UNIFORM_ci"][0]),
                                                                      abs(ci_u[1] - st[n]["delta_vs_UNIFORM_ci"][1])))
                assert val[f"T16_delta_ci_{v}_{n}_max_abs_diff"] < TOL, (v, n, ci_u, st[n]["delta_vs_UNIFORM_ci"])
            lost = br[:, pi] - bv[:, pi]
            rows_v[n] = {"yield_verifier": int(pv[pi, 0]), "shipped_verifier": int(pv[pi, 1]),
                         "spent_verifier": int(pv[pi, 3]),
                         "yield_reference": int(pr[pi, 0]), "shipped_reference": int(pr[pi, 1]),
                         "spent_reference": int(pr[pi, 3]),
                         "lost_to_false_accepts": int(pr[pi, 0] - pv[pi, 0]),
                         "lost_ci": T16.ci_of(lost), "lost_p": T16.pval(lost)}
        h1[v] = rows_v
    R["H1"] = {"budget": B_PER_PAIR * T * len(d["agents"]), "per_pair": B_PER_PAIR, "rows": h1,
               "note": ("Reference = accept bit AND gold bit. Rankings (q-hat, r-true) and the "
                        "Adaptive caps are computed from the verifier's bits in both replays, so "
                        "only the stopping rule differs. Reference precision is 1 by construction.")}
    print(f"[{time.time()-t0:5.0f}s] H1 bootstrap done", flush=True)

    # ---------------------------------------------------------------- H9 table from T14
    h9 = {}
    for v in CHECKS:
        h9[PAPER[v]] = [{"stratum_by_own_solve_rate": j + 1, "n_pairs": r["n_pairs"],
                         "own_solve_rate": r["p_own"], "other_agents_solve_rate": r["loao_key_mean"],
                         "measured": r["measured"], "measured_ci": r["measured_ci_fixed"],
                         "predicted": r["predicted"]}
                        for j, r in enumerate(sorted(t14["strata_ci"][v], key=lambda r: r["p_own"]))]
    R["H9"] = {"rows": h9, "note": ("Strata are cut on the other agents' solve rate; rows are "
               "ordered by the stratum's own mean solve rate, the x-axis of the paper's strata "
               "figure. CIs: repository bootstrap with stratum membership fixed (T14).")}

    # ---------------------------------------------------------------- N1 analytic curve
    eta, alpha, Kc = 0.85, 0.3, 10
    def lost(p):
        r = p * eta; q = alpha + p * (eta - alpha)
        return (1 - (1 - r) ** Kc) - (r / q) * (1 - (1 - q) ** Kc)
    grid = np.linspace(0.001, 0.999, 9981)
    Lg = np.array([lost(p) for p in grid])
    R["N1"] = {"params": {"eta": eta, "alpha": alpha, "K": Kc},
               "argmax_p": float(grid[Lg.argmax()]), "max": float(Lg.max()),
               "at": {str(p): float(lost(p)) for p in (0.05, 0.1, 0.2, 0.3, 0.5, 0.9)}}

    R["validation"] = val
    R["status"] = "complete"
    R["runtime_s"] = round(time.time() - t0, 1)
    T14.save_json(R, os.path.join(OUT, "result.json"))
    write_summary(R)
    print(f"[{time.time()-t0:5.0f}s] wrote {OUT}/result.json", flush=True)


def write_summary(R):
    L = ["# T32 summary", ""]
    c = R["C4"]
    L.append(f"C4: {c['n_solved']} of {c['n_pairs']} pairs have a correct attempt "
             f"({c['repositories_with_solved_pair']} repositories).")
    for v in CHECKS:
        x = c[v]; s = x["solved_pairs"]
        L.append(f"- {PAPER[v]}: all pairs {x['all_pairs']['measured']:.3f}; solved pairs "
                 f"{s['measured']:.3f} [{s['measured_ci'][0]:.3f}, {s['measured_ci'][1]:.3f}] "
                 f"(predicted {s['predicted']:.3f}); reference share on never-solved "
                 f"{x['reference_share_on_never_solved']:.3f}")
    L += ["", "H1 (B = 3 per pair): lost correct shipments = reference yield - verifier yield"]
    for v, rows_v in R["H1"]["rows"].items():
        for n, r in rows_v.items():
            L.append(f"- {PAPER[v]} {n}: verifier {r['yield_verifier']}, reference "
                     f"{r['yield_reference']}, lost {r['lost_to_false_accepts']} "
                     f"[{r['lost_ci'][0]:.0f}, {r['lost_ci'][1]:.0f}]")
    L += ["", "H7: " + R["H7"]["note"], "", f"N1: max L = {R['N1']['max']:.3f} at p = {R['N1']['argmax_p']:.3f}; "
          + ", ".join(f"L({p}) = {v:.3f}" for p, v in R["N1"]["at"].items())]
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
