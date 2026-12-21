"""(A) How many labelled attempts are needed to estimate a verifier's (eta, alpha) for a new agent?

Full FI log (per agent, 404-pair set) is treated as truth. Monte-Carlo subsamples:
  n_tasks in {5,10,20,30,50}, m attempts/task in {1,2,3,5,10}
  task sampling schemes:
    task  : n tasks drawn at random without replacement from the agent's ~101 tasks (literal design)
    repo  : repositories drawn at random without replacement, all their tasks taken, truncated to n
            (a team that labels a few projects)
    taskWR: tasks drawn WITH replacement (super-population view; removes the finite-population
            correction that flatters large designs when n*m approaches the 1,010-attempt log)
  attempts: m of the pair's 10 logged attempts drawn at random without replacement.
Outputs per agent x verifier x scheme x design: abs-error quantiles, P(|err|<=.05/.10), P(defined),
predicted K=10 forfeiture error, and self-debug-vs-direct alpha detection.
"""
import json, numpy as np
from scipy import stats
from common import *

R = 2000
SEED = 20261120
NS = [5, 10, 20, 30, 50]
MS = [1, 2, 3, 5, 10]
SCHEMES = ["task", "repo", "taskWR"]
K = 10

D = load("fi")
C, A, agent, task, repo, cost = D["C"], D["A"], D["agent"], D["task"], D["repo"], D["cost"]


def sample_tasks(rng, repos_of_tasks, n, scheme, R):
    T = len(repos_of_tasks)
    if scheme == "task":
        return np.argsort(rng.random((R, T)), axis=1)[:, :n]
    if scheme == "taskWR":
        return rng.integers(0, T, size=(R, n))
    # repo clusters
    ur = np.unique(repos_of_tasks)
    mem = {u: np.where(repos_of_tasks == u)[0] for u in ur}
    out = np.empty((R, n), int)
    for r in range(R):
        picks = []
        for u in rng.permutation(ur):
            picks.extend(rng.permutation(mem[u]).tolist())
            if len(picks) >= n:
                break
        out[r] = picks[:n]
    return out


def sample_attempts(rng, R, n, m):
    return np.argsort(rng.random((R, n, 10)), axis=2)[:, :, :m]


def plug_forfeit(p, eta, alpha, K=10):
    """1 - sum_t E(q_t,K) / sum_t E(r_t,K) with constant (eta, alpha); eta/alpha arrays of shape (R,)."""
    eta = np.asarray(eta, float)[:, None]
    alpha = np.asarray(alpha, float)[:, None]
    r = p[None, :] * eta
    q = r + (1 - p[None, :]) * alpha
    Eq = am.expected_attempts(q, K).sum(1)
    Er = am.expected_attempts(r, K).sum(1)
    return 1 - Eq / Er


def summarize_err(est, truth):
    ok = np.isfinite(est)
    e = est[ok] - truth
    ae = np.abs(e)
    if ok.sum() == 0:
        return {"p_defined": 0.0}
    return {"p_defined": float(ok.mean()),
            "abs_err_q90": float(np.quantile(ae, .9)),
            "abs_err_q50": float(np.quantile(ae, .5)),
            "signed_err_5_95": [float(np.quantile(e, .05)), float(np.quantile(e, .95))],
            "bias": float(e.mean()),
            "p_within_05": float((ae <= .05).mean()),
            "p_within_10": float((ae <= .10).mean()),
            # undefined estimates counted as failures
            "p_within_05_incl_undef": float((ae <= .05).sum() / len(est)),
            "p_within_10_incl_undef": float((ae <= .10).sum() / len(est))}


def icc_oneway(groups):
    """ANOVA ICC for binary outcomes grouped by pair (unequal group sizes)."""
    groups = [g for g in groups if len(g) > 0]
    k = len(groups)
    ns = np.array([len(g) for g in groups])
    N = ns.sum()
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - (ns ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


rng = np.random.default_rng(SEED)
results = {"config": {"R": R, "seed": SEED, "n_tasks": NS, "m": MS, "schemes": SCHEMES, "K": K},
           "truth": {}, "designs": [], "wrong_bins": {}, "icc": {}, "detection": [], "cost": {}}
raw_bins = {}  # (scheme, agent, v) -> list of (nwrong, abserr_alpha)

for a in AGENTS:
    s = np.where(agent == a)[0]
    Ca = C[s]
    Aa = {v: A[v][s] for v in VKEYS}
    ra = repo[s]
    p = Ca.mean(1)
    T = len(s)
    tr = {}
    for v in VKEYS:
        e = am.estimate_verifier_rates(Ca.ravel(), Aa[v].ravel())
        tr[v] = {"eta": e["eta"], "alpha": e["alpha"], "margin": e["eta"] - e["alpha"],
                 "forfeit_plugin_fulllog": float(plug_forfeit(p, [e["eta"]], [e["alpha"]])[0]),
                 "forfeit_measured": float(forfeit(Ca, Aa[v])),
                 "forfeit_perpair_pred": float(forfeit_pred(Ca, Aa[v]))}
        # within-pair correlation of false accepts (on wrong attempts) and of true accepts
        tr[v]["icc_alpha_within_pair"] = icc_oneway([Aa[v][i][~Ca[i]].astype(float) for i in range(T)])
        tr[v]["icc_alpha_within_repo"] = icc_oneway([Aa[v][ra == u][~Ca[ra == u]].astype(float) for u in np.unique(ra)])
    EqObs = {v: am.expected_attempts_unbiased(Aa[v].sum(1), 10, K).sum() for v in VKEYS}
    for v in VKEYS:
        tr[v]["forfeitB_fulllog_eta"] = float(1 - EqObs[v] / am.expected_attempts(p * tr[v]["eta"], K).sum())
    tr["_n_pairs"] = int(T)
    tr["_n_attempts"] = int(Ca.size)
    tr["_n_wrong"] = int((~Ca).sum())
    tr["_mean_wrong_per_pair"] = float((~Ca).sum(1).mean())
    results["truth"][a] = tr
    # cost per attempt for this agent
    cs = {c: cost[c][s] for c in cost}
    lab_both = cs["solver_usd"] + cs["v4_usd"] + cs["v5_usd"] + cs["primary_grader_usd"]
    results["cost"][a] = {
        "mean_solver_usd": float(cs["solver_usd"].mean()),
        "mean_samefamily_judge_usd": float(cs["v4_usd"].mean()),
        "mean_crossfamily_judge_usd": float(cs["v5_usd"].mean()),
        "mean_gold_grader_usd": float(cs["primary_grader_usd"].mean()),
        "mean_labelled_attempt_usd_both_judges": float(lab_both.mean()),
        "full_campaign_usd_components": float(lab_both.sum()),
        "full_campaign_usd_logged_field": float(cs["usd"].sum()),
        "n_attempts": int(Ca.size)}

    for scheme in SCHEMES:
        for n in NS:
            if n > T:
                continue
            for m in MS:
                ti = sample_tasks(rng, ra, n, scheme, R)          # (R, n)
                ai = sample_attempts(rng, R, n, m)                # (R, n, m)
                c = Ca[ti[:, :, None], ai]                         # (R, n, m)
                nc = c.sum((1, 2)).astype(float)
                nw = (n * m) - nc
                for v in VKEYS:
                    acc = Aa[v][ti[:, :, None], ai]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        eta_h = np.where(nc > 0, (acc & c).sum((1, 2)) / nc, np.nan)
                        alp_h = np.where(nw > 0, (acc & ~c).sum((1, 2)) / nw, np.nan)
                    mar_h = eta_h - alp_h
                    ok = np.isfinite(eta_h) & np.isfinite(alp_h)
                    fh = np.full(R, np.nan)
                    if ok.any():
                        fh[ok] = plug_forfeit(p, eta_h[ok], alp_h[ok])
                    # variant B: per-pair close rate from observed verdicts (label-free, unbiased E-hat),
                    # reference arm r_t = p_t * eta_hat; alpha enters only through the observed accepts.
                    fh2 = np.full(R, np.nan)
                    okb = np.isfinite(eta_h)
                    if okb.any():
                        Er = am.expected_attempts(p[None, :] * eta_h[okb][:, None], K).sum(1)
                        fh2[okb] = 1 - EqObs[v] / Er
                    # self-assessed cluster-robust 90% CI coverage for alpha (team computes it from its sample)
                    w_t = (~c).sum(2).astype(float)
                    f_t = (acc & ~c).sum(2).astype(float)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        z = (f_t - alp_h[:, None] * w_t) / w_t.mean(1, keepdims=True)
                        se = z.std(1, ddof=1) / np.sqrt(n)
                    tcrit = stats.t.ppf(.95, n - 1)
                    cov = np.abs(alp_h - tr[v]["alpha"]) <= tcrit * se
                    rec = {"agent": a, "verifier": PAPER[v], "vkey": v, "scheme": scheme, "n_tasks": n, "m": m,
                           "N_labelled": n * m,
                           "mean_correct": float(nc.mean()), "mean_wrong": float(nw.mean()),
                           "wrong_q10": float(np.quantile(nw, .1)),
                           "eta": summarize_err(eta_h, tr[v]["eta"]),
                           "alpha": summarize_err(alp_h, tr[v]["alpha"]),
                           "margin": summarize_err(mar_h, tr[v]["margin"]),
                           "forfeit_vs_fulllog_plugin": summarize_err(fh, tr[v]["forfeit_plugin_fulllog"]),
                           "forfeit_vs_measured": summarize_err(fh, tr[v]["forfeit_measured"]),
                           "forfeitB_vs_measured": summarize_err(fh2, tr[v]["forfeit_measured"]),
                           "alpha_sd": float(np.nanstd(alp_h)),
                           "alpha_selfCI90_coverage": float(np.mean(cov[np.isfinite(se) & (se > 0)])) if (np.isfinite(se) & (se > 0)).any() else None,
                           "approx_usd": float(n * m * results["cost"][a]["mean_labelled_attempt_usd_both_judges"]),
                           "frac_of_campaign": float(n * m / Ca.size)}
                    results["designs"].append(rec)
                    raw_bins.setdefault((scheme, a, v), []).append(np.c_[nw, np.abs(alp_h - tr[v]["alpha"])])

# wrong-attempt bins: what alpha-hat rests on
BINS = [1, 10, 20, 40, 60, 80, 120, 160, 240, 320, 2000]
for (scheme, a, v), lst in raw_bins.items():
    arr = np.vstack(lst)
    arr = arr[np.isfinite(arr[:, 1])]
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (arr[:, 0] >= lo) & (arr[:, 0] < hi)
        if sel.sum() < 200:
            continue
        ae = arr[sel, 1]
        out.append({"wrong_lo": lo, "wrong_hi": hi, "n_draws": int(sel.sum()),
                    "abs_err_q90": float(np.quantile(ae, .9)),
                    "p_within_05": float((ae <= .05).mean()), "p_within_10": float((ae <= .10).mean())})
    results["wrong_bins"][f"{scheme}|{a}|{PAPER[v]}"] = out

# ---- self-debug vs direct alpha increase detection (paired: same tasks for both scaffolds) ----
for base, sd in [("a1", "a2"), ("a3", "a4")]:
    sb = {t: i for i, t in zip(np.where(agent == base)[0], task[agent == base])}
    ss = {t: i for i, t in zip(np.where(agent == sd)[0], task[agent == sd])}
    common = [t for t in sb if t in ss]
    ib = np.array([sb[t] for t in common]); isd = np.array([ss[t] for t in common])
    rc = repo[ib]
    for v in VKEYS:
        truth_d = (A[v][isd][~C[isd]].mean() - A[v][ib][~C[ib]].mean())
        for scheme in SCHEMES:
            for n in NS:
                for m in MS:
                    ti = sample_tasks(rng, rc, n, scheme, R)
                    alph, zs = [], []
                    for idx in (ib, isd):
                        ai = sample_attempts(rng, R, n, m)
                        c = C[idx][ti[:, :, None], ai]
                        acc = A[v][idx][ti[:, :, None], ai]
                        w_t = (~c).sum(2).astype(float)
                        f_t = (acc & ~c).sum(2).astype(float)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            ah = f_t.sum(1) / w_t.sum(1)
                            z = (f_t - ah[:, None] * w_t) / w_t.mean(1, keepdims=True)
                        alph.append(ah); zs.append(z)
                    d = alph[1] - alph[0]
                    with np.errstate(invalid="ignore"):
                        se = (zs[1] - zs[0]).std(1, ddof=1) / np.sqrt(n)
                    tcrit = stats.t.ppf(.95, n - 1)
                    okd = np.isfinite(d)
                    det = okd & np.isfinite(se) & (se > 0) & (d / np.where(se > 0, se, 1) > tcrit)
                    results["detection"].append({
                        "pair": f"{base}->{sd}", "verifier": PAPER[v], "vkey": v, "scheme": scheme,
                        "n_tasks": n, "m": m, "N_labelled_per_agent": n * m,
                        "true_alpha_increase": float(truth_d),
                        "p_sign_correct": float((d[okd] > 0).mean()) if okd.any() else None,
                        "p_detected_one_sided_5pct": float(det.mean()),
                        "diff_5_95": [float(np.nanquantile(d, .05)), float(np.nanquantile(d, .95))]})

json.dump(results, open("/home/claude/rb/out/ws3_samplesize_value/subsample_results.json", "w"), indent=1)
print("done", len(results["designs"]), len(results["detection"]))
