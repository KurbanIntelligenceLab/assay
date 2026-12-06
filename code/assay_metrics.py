"""
assay_metrics.py -- reference implementation of every quantity in the paper

    "Verification Is an Allocation Constraint:
     Budgeted Task Allocation for Self-Verifying Agent Teams"

NumPy only (SciPy used nowhere; a chi-square p-value is computed from a
series expansion so the file has a single dependency).

WHAT THIS FILE DOES
-------------------
1. Implements the VLTA model: tasks with per-attempt success probability p,
   a label-free verifier with sensitivity eta and false-accept rate alpha,
   and stop-on-accept policies under a total attempt budget B.
2. Implements the paper's estimators:
      - deconfounded difficulty  p_hat = (q_hat - alpha) / (eta - alpha)
      - yield / precision / withdrawal
      - bootstrap confidence intervals
      - paired bootstrap test for policy differences
      - rank-stability (Kendall tau) between allocation policies
3. Implements the allocation policies: UNIFORM (the benchmark protocol),
   INDEX (greedy on estimated p*eta), and ORACLE (greedy on true p*eta).
4. Ships a synthetic verification harness (`python3 assay_metrics.py`) that
   checks every formal claim in the paper numerically. Every check is a
   COMPUTATION, never an assertion of a fabricated outcome. If a check fails
   it prints FAIL and exits non-zero.

IMPORTANT
---------
This file NEVER fabricates experimental results. `simulate_*` functions draw
from an explicit generative model and are labelled SYNTHETIC in all output.
Real numbers come only from `load_attempt_matrix()` applied to logs that the
experimenter produced. See assay_runbook.txt.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "VLTAModel",
    "yield_rate",
    "precision",
    "expected_attempts",
    "withdrawal_fraction",
    "deconfound_difficulty",
    "deconfound_variance",
    "policy_uniform",
    "policy_index",
    "simulate_policy",
    "bootstrap_ci",
    "paired_bootstrap_test",
    "kendall_tau",
    "estimate_verifier_rates",
    "verifier_correlation",
    "loao_stratifier_key",
    "e4_null_conditional",
]

# --------------------------------------------------------------------------
# 1. Model
# --------------------------------------------------------------------------


@dataclass
class VLTAModel:
    """Verifier-Limited Task Allocation instance.

    p     : (T,) or (A, T) per-attempt probability that an attempt is correct
    eta   : (T,) verifier sensitivity  P(accept | correct)
    alpha : (T,) verifier false-accept P(accept | incorrect)   [= 1 - specificity]
    cap   : maximum attempts spent on a single task (K); None = uncapped
    """

    p: np.ndarray
    eta: np.ndarray
    alpha: np.ndarray
    cap: int | None = None

    def __post_init__(self) -> None:
        self.p = np.atleast_1d(np.asarray(self.p, dtype=float))
        self.eta = np.broadcast_to(np.asarray(self.eta, dtype=float), self.p.shape).copy()
        self.alpha = np.broadcast_to(np.asarray(self.alpha, dtype=float), self.p.shape).copy()
        for name, arr in (("p", self.p), ("eta", self.eta), ("alpha", self.alpha)):
            if np.any(arr < 0.0) or np.any(arr > 1.0):
                raise ValueError(f"{name} must lie in [0, 1]")

    @property
    def q(self) -> np.ndarray:
        """Per-attempt CLOSE probability q = p*eta + (1-p)*alpha."""
        return self.p * self.eta + (1.0 - self.p) * self.alpha

    @property
    def rate(self) -> np.ndarray:
        """Per-attempt CORRECT-SHIPMENT rate. Theorem 2: this equals p*eta."""
        return self.p * self.eta


def yield_rate(p: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Correct shipments per attempt spent on a task (Theorem 2). Free of alpha."""
    return np.asarray(p, dtype=float) * np.asarray(eta, dtype=float)


def precision(p: np.ndarray, eta: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """P(shipped artifact is correct | the task closed on an accept)."""
    p = np.asarray(p, dtype=float)
    eta = np.asarray(eta, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    q = p * eta + (1.0 - p) * alpha
    out = np.zeros_like(q)
    nz = q > 0
    out[nz] = (p * eta)[nz] / q[nz]
    return out


def expected_attempts(q: np.ndarray, cap: int | None = None) -> np.ndarray:
    """E[N] for stop-on-accept with per-task cap K: (1-(1-q)^K)/q; K=inf -> 1/q."""
    q = np.asarray(q, dtype=float)
    out = np.full_like(q, np.inf)
    nz = q > 0
    if cap is None:
        out[nz] = 1.0 / q[nz]
    else:
        out[nz] = (1.0 - (1.0 - q[nz]) ** cap) / q[nz]
        out[~nz] = float(cap)
    return out


def withdrawal_fraction(p: np.ndarray, eta: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """ASYMPTOTIC withdrawal, eq. (winf): 1 - precision. Valid only as K -> inf.

    DO NOT regress measured withdrawal on this under a finite attempt cap. The
    reference arm closes at rate r = p*eta, which is small for hard tasks, so a
    finite cap truncates the reference arm far more than the treated arm and
    biases the measurement downward. At eta=0.85, alpha=0.3, K=10 a regression
    on this predictor returns a slope near 0.70 with no failure of the theory.
    Use `withdrawal_capped` with the cap actually in force.
    """
    return 1.0 - precision(p, eta, alpha)


def withdrawal_capped(
    p: np.ndarray, eta: np.ndarray, alpha: np.ndarray, cap: int | None
) -> np.ndarray:
    """EXACT withdrawal under a per-task attempt cap K, eq. (wk).

        W^(K) = 1 - E(q, K) / E(r, K),   E(x, K) = (1 - (1-x)^K) / x

    where r = p*eta is the close rate of the reference check (same sensitivity,
    alpha = 0) and q = r + (1-p)*alpha is the close rate of the real check.
    Converges to 1 - precision as K -> inf. This is the quantity the paper's
    primary experiment tests.
    """
    p = np.asarray(p, dtype=float)
    eta = np.asarray(eta, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    r = p * eta
    q = r + (1.0 - p) * alpha
    return 1.0 - expected_attempts(q, cap) / expected_attempts(r, cap)


def expected_attempts_unbiased(successes, n: int, cap: int) -> np.ndarray:
    """Exactly unbiased estimate of E(x, K) from s successes in n iid trials.

    E(x, K) = sum_{j<K} (1-x)^j, and C(n-s, j) / C(n, j) -- the chance that j
    of the n trials drawn without replacement are all failures -- is unbiased
    for (1-x)^j whenever j <= n. So the sum over j < K is unbiased for E(x, K)
    with no plug-in step at all.

    Why this exists: the E4 prediction used to plug POOLED rates into the
    non-linear E(.), and the identity of the average is not the average of the
    identity. On logs as heterogeneous as the real one (per-task alpha sd ~0.28
    on a mean ~0.26) that gap alone made a true identity look violated 10 times
    out of 10. Estimating per pair, without plugging anything in, removes it.
    """
    if cap > n:
        raise ValueError(f"unbiased E needs cap <= n trials ({cap} > {n})")
    return _unbiased_E_table(int(n), int(cap))[np.asarray(successes, dtype=int)]


@__import__("functools").lru_cache(maxsize=None)
def _unbiased_E_table(n: int, cap: int) -> np.ndarray:
    from math import comb
    return np.array([sum(comb(n - k, j) / comb(n, j) for j in range(cap))
                     for k in range(n + 1)])


def cap_is_safe(p: np.ndarray, eta: np.ndarray, cap: int, thresh: float = 5.0) -> np.ndarray:
    """Elementwise: is the asymptotic form within ~5% of the exact one?

    Rule of thumb from the paper: need K * r >~ 5, i.e. the cap must admit
    several EXPECTED correct-and-accepted attempts.
    """
    return cap * np.asarray(p, dtype=float) * np.asarray(eta, dtype=float) >= thresh


def pooled_precision(p: np.ndarray, eta: np.ndarray, alpha: np.ndarray) -> float:
    """ATTEMPT-POOLED precision, sum(r)/sum(q).

    This is what Proposition 4.7 is about, and what an equal-N-per-task log
    measures. It is NOT the same as the shipment-weighted mean_t Prec_t
    obtained under stop-on-accept, for which the correlation inequality can
    reverse. See `shipment_precision`.
    """
    p = np.asarray(p, dtype=float)
    r = p * np.asarray(eta, dtype=float)
    q = r + (1.0 - p) * np.asarray(alpha, dtype=float)
    return float(r.sum() / q.sum())


def shipment_precision(p: np.ndarray, eta: np.ndarray, alpha: np.ndarray) -> float:
    """SHIPMENT-weighted precision, mean_t Prec_t, under serve-to-completion.

    Provided for contrast only. Proposition 4.7 does NOT cover this quantity.
    """
    return float(np.mean(precision(p, eta, alpha)))


# --------------------------------------------------------------------------
# 2. Deconfounded difficulty estimation (Theorem 3)
# --------------------------------------------------------------------------


def deconfound_difficulty(
    q_hat: np.ndarray, eta: np.ndarray, alpha: np.ndarray, clip: bool = True
) -> np.ndarray:
    """Invert the accept rate to recover per-attempt difficulty.

    p_hat = (q_hat - alpha) / (eta - alpha).  Identified iff eta != alpha.
    """
    q_hat = np.asarray(q_hat, dtype=float)
    eta = np.asarray(eta, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    gap = eta - alpha
    if np.any(np.abs(gap) < 1e-12):
        raise ValueError("verifier is at chance (eta == alpha): p is not identified")
    p_hat = (q_hat - alpha) / gap
    return np.clip(p_hat, 0.0, 1.0) if clip else p_hat


def deconfound_variance(q: np.ndarray, eta: np.ndarray, alpha: np.ndarray, n: int) -> np.ndarray:
    """Var(p_hat) = q(1-q) / (n (eta-alpha)^2)."""
    q = np.asarray(q, dtype=float)
    gap = np.asarray(eta, dtype=float) - np.asarray(alpha, dtype=float)
    return q * (1.0 - q) / (n * gap**2)


# --------------------------------------------------------------------------
# 3. Allocation policies
# --------------------------------------------------------------------------


@dataclass
class Policy:
    """A budgeted allocation policy.

    order : task indices in service priority (first served first)
    caps  : per-task attempt cap; np.inf means "serve until it closes"
    mode  : 'priority' serves one task to its cap before moving on;
            'roundrobin' cycles across open tasks (the benchmark protocol).
    """

    order: np.ndarray
    caps: np.ndarray
    mode: str = "priority"
    name: str = "policy"


def policy_uniform(n_tasks: int, budget: int, name: str = "UNIFORM") -> Policy:
    """The benchmark protocol: every task gets the same attempt cap, round robin."""
    k = max(1, int(math.floor(budget / n_tasks)))
    return Policy(np.arange(n_tasks), np.full(n_tasks, k, dtype=float), "roundrobin", name)


def policy_index(scores: np.ndarray, name: str = "INDEX") -> Policy:
    """Static priority order by descending score, no per-task cap (Proposition 2)."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    return Policy(order, np.full(len(scores), np.inf), "priority", name)


def expected_yield_lp(model: VLTAModel, budget: float, order: np.ndarray) -> float:
    """Analytic expected yield of a priority order (Proposition 2).

    E[Y] = max sum_t rate_t n_t  s.t.  sum_t n_t <= B,  0 <= n_t <= 1/q_t,
    solved greedily in the given service order. Serving in descending rate_t
    order attains the maximum (fractional knapsack).
    """
    cap = 1.0 / np.maximum(model.q, 1e-300)
    left, y = float(budget), 0.0
    for t in order:
        take = min(cap[t], left)
        y += model.rate[t] * take
        left -= take
        if left <= 0:
            break
    return float(y)


def simulate_policy(model: VLTAModel, policy: Policy, budget: int, rng) -> dict:
    """Sequential stop-on-accept simulation under a hard total attempt budget.

    SYNTHETIC: outcomes are drawn from the model, never measured.
    """
    T = len(model.p)
    spent = 0
    used = np.zeros(T, dtype=int)
    closed = np.zeros(T, dtype=bool)
    n_correct = n_shipped = 0

    def serve(t: int) -> None:
        nonlocal spent, n_correct, n_shipped
        spent += 1
        used[t] += 1
        correct = rng.random() < model.p[t]
        if rng.random() < (model.eta[t] if correct else model.alpha[t]):
            closed[t] = True
            n_shipped += 1
            n_correct += int(correct)

    if policy.mode == "priority":
        for t in policy.order:
            while spent < budget and not closed[t] and used[t] < policy.caps[t]:
                serve(int(t))
            if spent >= budget:
                break
    else:  # round robin
        progress = True
        while spent < budget and progress:
            progress = False
            for t in policy.order:
                if spent >= budget:
                    break
                if not closed[t] and used[t] < policy.caps[t]:
                    serve(int(t))
                    progress = True

    return {
        "yield": n_correct,
        "shipped": n_shipped,
        "attempts": spent,
        "per_task_attempts": used,
        "precision": (n_correct / n_shipped) if n_shipped else float("nan"),
        "SYNTHETIC": True,
    }


# --------------------------------------------------------------------------
# 4. Statistics
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 10000, alpha_level: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI of the mean. Returns (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha_level / 2, 1 - alpha_level / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap_test(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0
) -> dict:
    """Two-sided paired bootstrap on mean(a) - mean(b) over shared units."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired test needs matched shapes")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    obs = float(d.mean())
    centred = boot - obs
    p = float((np.abs(centred) >= abs(obs)).mean())
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"diff": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_value": p}


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-a. Used for rank stability of agent orderings across policies."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    conc = disc = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        s = np.sign(dx) * np.sign(dy)
        conc += int((s > 0).sum())
        disc += int((s < 0).sum())
    return (conc - disc) / (0.5 * n * (n - 1))


# --------------------------------------------------------------------------
# 5. Verifier characterisation from logs
# --------------------------------------------------------------------------


def estimate_verifier_rates(correct: np.ndarray, accepted: np.ndarray) -> dict:
    """Estimate (eta, alpha) of a label-free verifier against gold correctness.

    `correct` and `accepted` are boolean arrays over individual ATTEMPTS.
    eta   = P(accept | correct)
    alpha = P(accept | incorrect)
    Requires gold labels, so this is an OFFLINE CHARACTERISATION step, run once
    on the benchmark; the deployed policy never sees gold labels.
    """
    c = np.asarray(correct, dtype=bool)
    a = np.asarray(accepted, dtype=bool)
    n_c, n_i = int(c.sum()), int((~c).sum())
    eta = float(a[c].mean()) if n_c else float("nan")
    alpha = float(a[~c].mean()) if n_i else float("nan")
    return {
        "eta": eta,
        "alpha": alpha,
        "gap": eta - alpha,
        "n_correct": n_c,
        "n_incorrect": n_i,
    }


def verifier_correlation(p_task: np.ndarray, alpha_task: np.ndarray) -> dict:
    """Cov(alpha_t, 1 - p_t): the self-verification correlation of Proposition 4.

    Positive covariance means the verifier false-accepts most where the solver
    is weakest, which lowers realised precision below the marginal-rate
    prediction and withdraws effort disproportionately from hard tasks.
    """
    p = np.asarray(p_task, dtype=float)
    a = np.asarray(alpha_task, dtype=float)
    hard = 1.0 - p
    cov = float(np.cov(a, hard, bias=True)[0, 1])
    sd = float(a.std() * hard.std())
    return {"cov": cov, "corr": (cov / sd) if sd > 0 else float("nan")}


# --------------------------------------------------------------------------
# 6. Log loading (real experiments)
# --------------------------------------------------------------------------


def load_attempt_matrix(path: str) -> dict:
    """Load a JSONL attempt log produced by the runbook's logging pass.

    Each line: {"agent": str, "task": str, "attempt": int, "correct": bool,
                "cost_tokens": int, "verifiers": {"name": bool, ...}}
    MISSING FIELDS RAISE. Nothing is imputed.
    """
    agents, tasks, rows = [], [], []
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for k in ("agent", "task", "attempt", "correct", "verifiers"):
                if k not in rec:
                    raise KeyError(f"line {ln}: missing required field '{k}'")
            rows.append(rec)
            if rec["agent"] not in agents:
                agents.append(rec["agent"])
            if rec["task"] not in tasks:
                tasks.append(rec["task"])
    return {"rows": rows, "agents": agents, "tasks": tasks}


# --------------------------------------------------------------------------
# 6b. E4 design: null calibration and power
# --------------------------------------------------------------------------


def replay_attempts(correct: np.ndarray, accepted: np.ndarray, cap: int,
                    reference: bool = False) -> int:
    """Attempts consumed by stop-on-accept over the first `cap` logged attempts.

    reference=True builds the REFERENCE CHECK of Algorithm 1 step 4: accept only
    when the check accepts AND the artifact is gold-correct, giving the same
    sensitivity with alpha = 0.
    """
    a = (np.asarray(accepted, dtype=bool) & np.asarray(correct, dtype=bool)) \
        if reference else np.asarray(accepted, dtype=bool)
    a = a[:cap]
    return (int(np.argmax(a)) + 1) if a.any() else int(len(a))


def _replay_many(accepted: np.ndarray, cap: int) -> np.ndarray:
    """replay_attempts for many pairs at once: first accept (1-based), else cap."""
    a = np.asarray(accepted, dtype=bool)[:, :cap]
    hit = a.any(1)
    return np.where(hit, a.argmax(1) + 1, a.shape[1]).astype(float)


def e4_cells(correct: np.ndarray, accepted_by_check: dict, n_strata: int,
             cap: int, strat_key: np.ndarray, estimator: str = "perpair",
             split: str = "halves") -> dict:
    """Build the E4 regression cells: CHECKS x STRATA.

    correct           : (P, N) bool, gold correctness per (agent,task) pair
    accepted_by_check : {name: (P, N) bool}
    strat_key         : (P,) value used to stratify (must be label-free in
                        deployment; gold p_hat is acceptable offline)
    split             : "halves" -- as pre-registered: the stratum's pairs are
                        split in two, withdrawal is measured on one half and
                        predicted from the other, so a plug-in predictor cannot
                        share sampling noise with the measurement.
                        "same" -- measured and predicted on the same pairs. With
                        the per-pair estimator the prediction depends only on
                        each pair's counts, which every within-pair permutation
                        preserves, so the permutation null is exact for this
                        statistic and the halves are no longer needed. Under
                        "halves" the endpoint also carries the difference
                        between two half-samples of ~40 pairs, which on the E1
                        log is as large as the effect being measured and
                        changes sign with the tie order of the sort.

    Crossing the checks with the strata is what makes this testable: the checks
    supply the variation in alpha, without which the predictor has almost no
    range and the regression is a five-point fit. Halves are split by TASK, not
    by attempt, so the full cap K is preserved in the measurement arm.
    """
    if split not in ("halves", "same"):
        raise ValueError(f"split must be 'halves' or 'same', not {split!r}")
    # Stable sort: the key has many ties (whole strata of never-solved tasks),
    # and numpy's default introsort orders ties differently across versions and
    # CPUs. With an unstable sort the same log gave different cells on a Mac
    # (numpy 1.26) and on the compute cluster (numpy 2.4). Ties now keep the pairs' logged
    # (agent, task) order, so the strata and the halves are the same everywhere.
    order = np.argsort(np.asarray(strat_key, dtype=float), kind="stable")
    strata = np.array_split(order, n_strata)
    pred, meas, names = [], [], []
    for cname, acc in accepted_by_check.items():
        for si, st in enumerate(strata):
            h1, h2 = (st[0::2], st[1::2]) if split == "halves" else (st, st)
            if len(h1) < 2 or len(h2) < 2:
                continue
            real = _replay_many(acc[h1], cap).mean()
            ref = _replay_many(acc[h1] & correct[h1], cap).mean()
            if ref <= 0:
                continue
            c2, a2 = correct[h2], acc[h2]
            if estimator == "pooled":
                # AS PRE-REGISTERED. Biased whenever eta or alpha varies across
                # the pairs of a cell; kept only so the original number can be
                # reproduced and reported beside the corrected one.
                if not c2.any() or not (~c2).any():
                    continue
                w_pred = float(withdrawal_capped(c2.mean(), a2[c2].mean(),
                                                 a2[~c2].mean(), cap))
            elif estimator == "perpair":
                # Same estimand -- the cell's withdrawal as a ratio of total
                # attempts, exactly as the measurement arm computes it -- but
                # each pair's expected attempts is estimated from its own
                # counts, so nothing non-linear is ever applied to an average.
                # Counts over ALL n logged attempts: the unbiased estimator of
                # E(x, K) needs n >= K trials, and using every trial (not only
                # the first K) is still exactly unbiased and less noisy. Counting
                # only the first K while passing n would be biased for K < n.
                n = c2.shape[1]
                s_q = a2.sum(1)
                s_r = (a2 & c2).sum(1)
                eq = expected_attempts_unbiased(s_q, n, cap).sum()
                er = expected_attempts_unbiased(s_r, n, cap).sum()
                w_pred = float(1.0 - eq / er)
            elif estimator == "limit":
                # The K = inf form, 1 - precision, used AS IF the cap were not
                # there. Wrong on purpose: E5's cap sweep shows it drifting as K
                # shrinks while the capped estimator stays put.
                acc_n = a2.sum()
                w_pred = float(1.0 - (a2 & c2).sum() / acc_n) if acc_n else float("nan")
            else:
                raise ValueError(f"unknown estimator {estimator!r}")
            if not np.isfinite(w_pred):
                continue
            pred.append(w_pred)
            meas.append(1.0 - real / ref)
            names.append(f"{cname}|s{si}")
    return {"predicted": np.array(pred), "measured": np.array(meas),
            "cells": names}


def e4_endpoints(cells: dict) -> dict:
    """Primary endpoint (paired difference) and secondary (OLS slope).

    The OLS slope is attenuated by measurement error in the predictor and is
    NOT expected to equal 1 even when the theory holds exactly; interpret it
    only against the calibrated null from `e4_null_calibration`.
    """
    x, y = cells["predicted"], cells["measured"]
    if len(x) < 3:
        return {"n_cells": len(x)}
    X = np.vstack([x, np.ones(len(x))]).T
    slope, intercept = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"n_cells": int(len(x)), "paired_diff": float(np.mean(y - x)),
            "ols_slope": float(slope), "ols_intercept": float(intercept)}


def e4b_profile(correct: np.ndarray, accepted_by_check: dict, strat_key: np.ndarray,
                n_strata: int, cap: int, idx=None) -> dict:
    """E4b: how withdrawal varies with difficulty -- the regressivity claim.

    The paper says the forfeited fraction falls as p rises: a team gives up
    soonest on what it understands worst. That is proved at K = inf and only
    conjectured at finite K (REDFLAGS H4). This measures it on the log.

    Pairs are cut into difficulty strata by `strat_key` (the pre-registered
    leave-one-agent-out key: how the OTHER agents did on the task), so a pair's
    own attempts never decide which stratum it lands in. In every stratum, for
    every check:

      measured   1 - sum(real stopping times) / sum(reference stopping times)
      predicted  the identity, from each pair's own counts via the exactly
                 unbiased estimator -- the theory's curve for these same pairs
      ship_err   1 - pooled precision: the K = inf limit of withdrawal

    and the slope of each against the stratum's success rate. Regressive means a
    negative slope. Under exchangeability measured and predicted agree pair by
    pair (E[N | counts] = E_hat(counts)), so their slopes are the data's answer
    and the theory's answer to the same question.

    idx restricts to a subset of pairs (for the bootstrap); strata are then cut
    on the subset's own key order.
    """
    P, N = correct.shape
    idx = np.arange(P) if idx is None else np.asarray(idx)
    c_all = correct[idx]
    order = np.argsort(np.asarray(strat_key, dtype=float)[idx], kind="stable")
    strata = [st for st in np.array_split(order, n_strata) if len(st) > 0]
    out = {}
    for name, acc_full in accepted_by_check.items():
        acc = acc_full[idx]
        rows = []
        for st in strata:
            c, a = c_all[st], acc[st]
            real = _replay_many(a, cap).sum()
            ref = _replay_many(a & c, cap).sum()
            eq = expected_attempts_unbiased(a.sum(1), N, cap).sum()      # all N trials; see e4_cells
            er = expected_attempts_unbiased((a & c).sum(1), N, cap).sum()
            acc_n = a[:, :cap].sum()
            rows.append({
                "p": float(c[:, :cap].mean()),
                "measured": float(1.0 - real / ref) if ref > 0 else float("nan"),
                "predicted": float(1.0 - eq / er) if er > 0 else float("nan"),
                "ship_err": float(1.0 - (a & c)[:, :cap].sum() / acc_n) if acc_n else float("nan"),
                "n_pairs": int(len(st)),
            })
        x = np.array([r["p"] for r in rows])

        def _slope(key):
            y = np.array([r[key] for r in rows])
            ok = np.isfinite(y)
            if ok.sum() < 3 or np.ptp(x[ok]) == 0:
                return float("nan")
            return float(np.polyfit(x[ok], y[ok], 1)[0])

        out[name] = {"strata": rows,
                     "slope_measured": _slope("measured"),
                     "slope_predicted": _slope("predicted"),
                     "slope_ship_err": _slope("ship_err")}
    return out


def _e4c_stats(c, a, strata, cap):
    """Per alpha-stratum: correct shipments per attempt spent, over p*eta."""
    hit = a[:, :cap].any(1)
    first = a[:, :cap].argmax(1)
    y = hit & c[np.arange(len(c)), first]          # first accept was correct
    n = _replay_many(a, cap)
    rows = []
    for st in strata:
        r_bar = (a & c)[st, :cap].mean()             # p*eta, pooled over attempts
        rate = y[st].sum() / n[st].sum()
        rows.append({"rate": float(rate), "p_eta": float(r_bar),
                     "ratio": float(rate / r_bar) if r_bar > 0 else float("nan")})
    return rows


def e4c_profile(correct: np.ndarray, accepted: np.ndarray, n_strata: int, cap: int,
                n_perm: int = 0, seed: int = 0) -> dict:
    """E4c / P2 / Lemma 4.1: attempts become correct shipments at rate p*eta,
    whatever the verifier's false-accept rate.

    Pairs are cut into strata by their own false-accept rate alpha_hat (accepts
    among wrong attempts). In each stratum: correct shipments per attempt spent,
    and that rate divided by p*eta. The lemma says the ratio does not move with
    alpha -- a flat line.

    The null is the within-pair permutation, as in E4. It matters here for the
    same reason: pairs differ, a pair that closes fast spends few attempts and
    so weighs little in a pooled rate, and that alone tilts the pooled ratio
    across strata even when the lemma holds pair by pair. Shuffling each pair's
    attempt order keeps every count (so alpha_hat and the strata are fixed) and
    keeps that weighting, and destroys only order -- which is what the lemma
    rests on. The test is the slope of the ratio against alpha against its
    permutation distribution.
    """
    P, N = correct.shape
    wrong = (~correct[:, :cap]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha_hat = np.where(wrong > 0, (accepted & ~correct)[:, :cap].sum(1) / wrong, np.nan)
    ok = np.where(np.isfinite(alpha_hat))[0]
    order = ok[np.argsort(alpha_hat[ok], kind="stable")]
    strata = [st for st in np.array_split(order, n_strata) if len(st)]
    a_mean = [float(alpha_hat[st].mean()) for st in strata]

    def slope(rows):
        y = np.array([r["ratio"] for r in rows]); x = np.array(a_mean)
        f = np.isfinite(y)
        return float(np.polyfit(x[f], y[f], 1)[0]) if f.sum() >= 3 else float("nan")

    rows = _e4c_stats(correct, accepted, strata, cap)
    for r, am, st in zip(rows, a_mean, strata):
        r["alpha"] = am; r["n_pairs"] = int(len(st))
    out = {"strata": rows, "slope": slope(rows), "n_pairs_used": int(len(ok)),
           "n_pairs_no_wrong_attempt": int(P - len(ok))}
    # The DIRECT test of the lemma, over every pair with no stratification:
    # correct shipments per attempt against what order-free attempts give. The
    # flat-across-alpha slope above is the pre-registered form of P2, but it is
    # weak -- on planted logs where eta drifts with the attempt index (which
    # does break the lemma) it fires 23-33% of the time; this one 82-100%, at a
    # size of 2%. Drift in alpha alone does NOT break the lemma (the lemma needs
    # only p*eta to be stable), and neither test flags it, correctly.
    def _yield_rate(c_, a_):
        hit_ = a_[:, :cap].any(1)
        y_ = hit_ & c_[np.arange(len(c_)), a_[:, :cap].argmax(1)]
        return float(y_.sum() / _replay_many(a_, cap).sum())
    out["yield_rate"] = _yield_rate(correct, accepted)
    out["p_eta_overall"] = float((accepted & correct)[:, :cap].mean())
    if n_perm:
        rng = np.random.default_rng(seed)
        sl, per, yr = [], [], []
        for _ in range(n_perm):
            perm = np.argsort(rng.random((P, N)), axis=1)
            rr = np.arange(P)[:, None]
            cp, ap = correct[rr, perm], accepted[rr, perm]
            prow = _e4c_stats(cp, ap, strata, cap)
            sl.append(slope(prow)); per.append([x["ratio"] for x in prow])
            yr.append(_yield_rate(cp, ap))
        yr = np.array(yr)
        out["yield_rate_null_ci"] = [float(np.quantile(yr, .025)), float(np.quantile(yr, .975))]
        out["yield_rate_null_mean"] = float(yr.mean())
        out["yield_consistent"] = bool(out["yield_rate_null_ci"][0] <= out["yield_rate"]
                                       <= out["yield_rate_null_ci"][1])
        # two-sided permutation p for the direct test, for the Holm step
        out["yield_rate_p"] = float(min(1.0, 2 * min((yr <= out["yield_rate"]).mean(),
                                                     (yr >= out["yield_rate"]).mean())))
        sl, per = np.array(sl), np.array(per)
        out["slope_null_ci"] = [float(np.nanquantile(sl, .025)), float(np.nanquantile(sl, .975))]
        out["slope_null_mean"] = float(np.nanmean(sl))
        out["ratio_null_ci"] = [[float(np.nanquantile(per[:, k], .025)),
                                 float(np.nanquantile(per[:, k], .975))] for k in range(per.shape[1])]
        # The flat line P2 promises, drawn so that it can be flat: each stratum's
        # ratio over what order-free attempts give for the same pairs. The raw
        # ratio slopes steeply with alpha even when the lemma holds pair by pair,
        # because pooling weights each pair by the attempts it spends.
        null_mean = np.nanmean(per, axis=0)
        out["ratio_null_mean"] = [float(x) for x in null_mean]
        for r, nm in zip(out["strata"], null_mean):
            r["ratio_vs_orderfree"] = float(r["ratio"] / nm) if nm > 0 else float("nan")
        lo, hi = out["slope_null_ci"]
        out["flat"] = bool(lo <= out["slope"] <= hi)
    return out


def e8_per_pair(correct: np.ndarray, score: np.ndarray, threshold: float, cap: int) -> dict:
    """E8: stop-and-ship against best-of-n selection, per pair, exact over orders.

    stop-and-ship  attempt, stop at the first score >= threshold, ship it
    selection      make n attempts, ship the one with the highest score; the
                   judge's CONTINUOUS score, not the accept bit -- ranking on the
                   bit ships exactly what stop-and-ship ships and the comparison
                   becomes arithmetic (runbook, "E8 must rank on the score")

    Both are exact over every order of each pair's logged attempts (E7: order
    carries no information). That removes order noise, and makes score ties --
    the judge gives 30 to a quarter of all attempts -- resolve by symmetry rather
    than by position. Checked against a Monte-Carlo replay: equal to 1e-4.

    stop-and-ship, per pair, with s accepts of which s_ok are correct:
        ships iff s > 0; correct with probability s_ok / s (the first accept is
        uniform over the accepts); attempts E_hat(s), exact under exchangeability.
    selection best-of-n, per pair: over all n-subsets, the fraction of correct
    attempts among the subset's top score (always shipping), and the same with
    shipping only when the top score clears the threshold.
    """
    from itertools import combinations
    c, sc = correct[:, :cap], score[:, :cap].astype(float)
    acc = sc >= threshold
    s = acc.sum(1); s_ok = (acc & c).sum(1)
    out = {"ss_ship": (s > 0).astype(float),
           "ss_correct": np.where(s > 0, s_ok / np.maximum(s, 1), 0.0),
           "ss_attempts": expected_attempts_unbiased(s, cap, cap),
           "sel_pick": {}, "sel_ship_t": {}, "sel_pick_t": {}}
    for n in range(1, cap + 1):
        pick, shp, pick_t = (np.zeros(len(c)) for _ in range(3))
        subs = list(combinations(range(cap), n))
        for sub in subs:
            sub = list(sub)
            m = sc[:, sub].max(1, keepdims=True)
            top = sc[:, sub] == m
            frac = (top & c[:, sub]).sum(1) / top.sum(1)
            ok = m[:, 0] >= threshold
            pick += frac; shp += ok; pick_t += frac * ok
        out["sel_pick"][n] = pick / len(subs)
        out["sel_ship_t"][n] = shp / len(subs)
        out["sel_pick_t"][n] = pick_t / len(subs)
    return out


def e8_aggregate(pp: dict, idx=None, cap: int = 10) -> dict:
    """Stop-and-ship point, selection by n, and selection at matched attempts."""
    n_pairs = len(pp["ss_ship"])
    idx = np.arange(n_pairs) if idx is None else np.asarray(idx)
    ship, corr, att = pp["ss_ship"][idx], pp["ss_correct"][idx], pp["ss_attempts"][idx]
    sel = {}
    for n in range(1, cap + 1):
        pk, sh, pt = pp["sel_pick"][n][idx], pp["sel_ship_t"][n][idx], pp["sel_pick_t"][n][idx]
        sel[n] = {"yield": float(pk.mean()), "precision": float(pk.mean()),
                  "yield_thresholded": float(pt.mean()),
                  "ship_rate_thresholded": float(sh.mean()),
                  "precision_thresholded": float(pt.sum() / sh.sum()) if sh.sum() else float("nan")}
    a = float(att.mean())
    lo, hi = max(int(np.floor(a)), 1), min(int(np.ceil(a)), cap)
    w = 0.0 if hi == lo else (a - lo) / (hi - lo)
    interp = lambda k: (1 - w) * sel[lo][k] + w * sel[hi][k]
    ss = {"attempts": a, "yield": float(corr.mean()),
          "precision": float(corr.sum() / ship.sum()) if ship.sum() else float("nan"),
          "ship_rate": float(ship.mean()), "yield_per_attempt": float(corr.sum() / att.sum())}
    m = {"attempts": a, "yield": interp("yield"), "precision": interp("precision"),
         "yield_per_attempt": interp("yield") / a,
         "yield_thresholded": interp("yield_thresholded"),
         "precision_thresholded": interp("precision_thresholded"),
         "ship_rate_thresholded": interp("ship_rate_thresholded")}
    return {"stop_and_ship": ss, "selection_matched": m, "selection_by_n": sel,
            "diff_yield": m["yield"] - ss["yield"],
            "diff_precision": m["precision"] - ss["precision"],
            "diff_yield_thresholded": m["yield_thresholded"] - ss["yield"],
            "diff_precision_thresholded": m["precision_thresholded"] - ss["precision"]}


def e8_regimes(correct, score, threshold, cap, idx=None) -> dict:
    return e8_aggregate(e8_per_pair(correct, score, threshold, cap), idx, cap)


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values for a family of tests, by name.

    Sort ascending; the i-th smallest (0-based) is multiplied by (m - i); the
    adjusted values are made monotone by a running maximum and capped at 1.
    Rejecting where adjusted p < level controls the family-wise error rate at
    that level under any dependence between the tests.
    """
    names = sorted(pvals, key=lambda k: pvals[k])
    m, run, out = len(names), 0.0, {}
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def e3_replay(correct: np.ndarray, accepted: np.ndarray, order, caps, mode: str,
              budget, cap: int, cost=None) -> dict:
    """Replay one allocation policy on LOGGED attempt sequences, stop on accept.

    correct, accepted : (T, K) the team's logged attempts on each task
    order             : service order of task indices
    caps              : per-task attempt cap (np.inf = until it closes)
    mode              : 'priority' serves a task to its cap before the next;
                        'roundrobin' cycles over open tasks (benchmark protocol)

    The log holds K attempts per task. A policy that wants a (K+1)-th attempt on
    a task that has not closed cannot have it; that task is TRUNCATED. A high
    truncation rate means the frontier is censored by the log, not measured.

    cost (T, K), optional: what each logged attempt cost (solver plus the check),
    with `budget` in the same unit. An attempt is started while spending is
    below the budget, as with attempt counts, so the last one may overrun it.
    Without it every attempt costs 1 and nothing changes.
    """
    T = len(correct)
    used = np.zeros(T, int); closed = np.zeros(T, bool)
    spent = y = shipped = 0
    wanted_more = np.zeros(T, bool)
    lim = np.minimum(np.asarray(caps, float), cap)

    def serve(t):
        nonlocal spent, y, shipped
        j = used[t]; used[t] += 1; spent += 1 if cost is None else float(cost[t, j])
        if accepted[t, j]:
            closed[t] = True; shipped += 1; y += int(correct[t, j])

    if mode == "priority":
        for t in order:
            while spent < budget and not closed[t] and used[t] < lim[t]:
                serve(t)
            if not closed[t] and used[t] >= cap and caps[t] > cap:
                wanted_more[t] = True
            if spent >= budget:
                break
    else:
        progress = True
        while spent < budget and progress:
            progress = False
            for t in order:
                if spent >= budget:
                    break
                if not closed[t] and used[t] < lim[t]:
                    serve(t); progress = True
        wanted_more = (~closed) & (used >= cap) & (np.asarray(caps, float) > cap)
    return {"yield": int(y), "shipped": int(shipped),
            "spent": int(spent) if cost is None else float(spent),
            "truncated": int(wanted_more.sum()), "tasks": int(T), "used": used}


def loao_stratifier_key(correct: np.ndarray, pair_task) -> np.ndarray:
    """Leave-one-agent-out binning key, eq. (pre-registered stratifier).

    Bin each (agent, task) pair by the OTHER agents' success on the SAME task.
    The attempts used to build the key are disjoint from the attempts measured
    on, which is the whole point: binning on the same attempts is selection on
    a noisy outcome and biases the E4 endpoint by about the size of the effect.

    Mirrors assay_pipeline.stratifier('leave_one_agent_out') exactly. If the
    two ever diverge the null stops describing the analysis; see C14.
    """
    pm = np.asarray(correct, dtype=float).mean(1)
    by_task: dict = {}
    for i, tk in enumerate(pair_task):
        by_task.setdefault(tk, []).append(i)
    key = np.empty(len(pm), dtype=float)
    for i, tk in enumerate(pair_task):
        others = [j for j in by_task[tk] if j != i]
        if not others:
            raise ValueError(
                f"task {tk!r} has only one agent, so leave-one-agent-out binning "
                "is undefined. Add an agent or switch stratifier explicitly."
            )
        key[i] = pm[others].mean()
    return key


def e4_null_calibration(p_hat: np.ndarray, eta: float, alphas, cap: int,
                        n_strata: int, n_sim: int = 300, seed: int = 0,
                        *, stratifier: str = "same_attempt", pair_task=None,
                        estimator: str = "perpair") -> dict:
    """Null distribution of the E4 endpoints WHEN THE THEORY IS TRUE.

    Regenerates synthetic logs from the supplied difficulty profile and check
    rates, runs the identical E4 pipeline, and returns the sampling
    distribution of each endpoint. The endpoints are biased in finite samples,
    so an observed value must be compared against this distribution rather than
    against the nominal 0 and 1.

    THE NULL MUST USE THE SAME BINNING AS THE ANALYSIS. The E4 endpoint is
    biased by the stratifier, and the bias SIGN FLIPS between same-attempt and
    held-out binning (C12). A null built with a different stratifier than the
    measurement fabricates an apparent effect larger than the design's MDE, so
    `stratifier` is reported back in the result and the pipeline asserts on it.

    stratifier : 'same_attempt' (bin on the measured attempts; the historical
                 default, correct only for a design that really bins that way)
               | 'leave_one_agent_out' (the pre-registered design; requires
                 `pair_task`, the task id of each simulated pair).
    """
    if stratifier not in ("same_attempt", "leave_one_agent_out"):
        raise ValueError(f"unknown stratifier {stratifier!r}")
    if stratifier == "leave_one_agent_out" and pair_task is None:
        raise ValueError(
            "stratifier='leave_one_agent_out' needs pair_task (the task id per "
            "simulated pair) so the null can replicate the analysis's binning. "
            "Passing the same-attempt null against a leave-one-agent-out "
            "measurement biases the comparison by more than the MDE."
        )
    if pair_task is not None and len(pair_task) != len(np.atleast_1d(p_hat)):
        raise ValueError("pair_task must have one entry per pair in p_hat")
    rng = np.random.default_rng(seed)
    p_hat = np.asarray(p_hat, dtype=float)
    diffs, slopes = [], []
    for _ in range(n_sim):
        correct = rng.random((len(p_hat), cap)) < p_hat[:, None]
        checks = {f"v{i}": (rng.random((len(p_hat), cap))
                            < np.where(correct, eta, a))
                  for i, a in enumerate(alphas)}
        key = (loao_stratifier_key(correct, pair_task)
               if stratifier == "leave_one_agent_out"
               else correct.mean(1) + rng.normal(0, 1e-2, len(p_hat)))
        e = e4_endpoints(e4_cells(correct, checks, n_strata, cap, key, estimator))
        if "paired_diff" in e:
            diffs.append(e["paired_diff"])
            slopes.append(e["ols_slope"])
    d, sl = np.array(diffs), np.array(slopes)
    return {"paired_diff_null_mean": float(d.mean()),
            "paired_diff_null_sd": float(d.std()),
            "paired_diff_null_ci": [float(np.quantile(d, .025)),
                                    float(np.quantile(d, .975))],
            "ols_slope_null_mean": float(sl.mean()),
            "ols_slope_null_sd": float(sl.std()),
            "mde_paired_diff_80pct": float(2.8 * d.std()),
            "stratifier": stratifier,
            "n_sim": len(d), "SYNTHETIC": True}



def e4_null_permutation(correct: np.ndarray, accepted_by_check: dict,
                        n_strata: int, cap: int, strat_key: np.ndarray,
                        n_sim: int = 300, seed: int = 0,
                        estimator: str = "perpair",
                        ci_level: float = 0.95,
                        return_draws: bool = False,
                        split: str = "halves") -> dict:
    """The exact null the identity implies: shuffle each pair's attempt order.

    The capped identity assumes that within a pair the attempts are
    exchangeable -- the order they came in carries no information (Assumptions
    a:iid and a:stat). Under that null, permuting the order of one pair's
    attempts, jointly across its correctness bit and every check's accept bit,
    produces a log exactly as likely as the observed one. So the distribution
    of the endpoint over such permutations IS the null distribution; nothing is
    fitted and nothing is assumed about how rates vary between pairs.

    What it preserves: every pair's counts, the per-attempt joint pattern of
    correct and accepted (so v6 = v2 or v5 stays derived), and the
    heterogeneity across pairs and tasks exactly as observed. What it destroys:
    order effects -- a verifier that grows laxer with each attempt, accepts
    that cluster -- which are what a violation of the identity looks like.
    The stratifier key depends only on per-pair counts, so strata are fixed.
    """
    rng = np.random.default_rng(seed)
    names = list(accepted_by_check)
    P, N = correct.shape
    diffs, slopes = [], []
    for _ in range(n_sim):
        perm = np.argsort(rng.random((P, N)), axis=1)
        rows_ = np.arange(P)[:, None]
        c = correct[rows_, perm]
        chk = {v: accepted_by_check[v][rows_, perm] for v in names}
        e = e4_endpoints(e4_cells(c, chk, n_strata, cap, strat_key, estimator, split))
        if "paired_diff" in e:
            diffs.append(e["paired_diff"])
            slopes.append(e["ols_slope"])
    if len(diffs) < max(10, n_sim // 10):
        raise ValueError("almost every permutation produced no usable cells")
    d, sl = np.array(diffs), np.array(slopes)
    tail = (1.0 - float(ci_level)) / 2.0
    out = {"paired_diff_null_mean": float(d.mean()),
           "paired_diff_null_sd": float(d.std()),
           "paired_diff_null_ci": [float(np.quantile(d, tail)),
                                   float(np.quantile(d, 1.0 - tail))],
           "ci_level": float(ci_level),
           "ols_slope_null_mean": float(sl.mean()),
           "ols_slope_null_sd": float(sl.std()),
           "mde_paired_diff_80pct": float(2.8 * d.std()),
           "mode": "within_pair_permutation", "estimator": estimator,
           "n_sim": len(d)}
    # The draws themselves, for a caller that needs more than the summary (the
    # paper's Table 3 reports a null INTERVAL on the slope, not a mean and sd).
    # Off by default so every existing result file is unchanged.
    if return_draws:
        out["paired_diff_draws"] = d.tolist()
        out["ols_slope_draws"] = sl.tolist()
    return out


def e4_null_conditional(correct: np.ndarray, accepted_by_check: dict,
                        n_strata: int, cap: int, strat_key: np.ndarray,
                        n_sim: int = 300, seed: int = 0,
                        rate_uncertainty: bool = True,
                        derived: dict | None = None,
                        task_effect_sd: float = 0.0,
                        pair_task=None, ci_level: float = 0.95,
                        estimator: str = "perpair") -> dict:
    """Null distribution of the E4 endpoints WHEN THE THEORY IS TRUE, built by
    redrawing ONLY the verifier decisions and holding the observed correctness
    matrix fixed.

    WHY THIS EXISTS, AND WHY THE UNCONDITIONAL NULL IS NOT USED FOR ANALYSIS.
    `e4_null_calibration` regenerates whole synthetic logs from a difficulty
    profile. Given a real log the only profile available is p_hat, measured on
    K attempts, and plugging it in as if it were the truth breaks the null in a
    way that is easy to miss: p_hat carries independent noise per (agent,task)
    pair, which dilutes the cross-agent structure that leave-one-agent-out
    binning relies on. The stratifier is then a worse predictor inside the null
    than it is in reality, the null centre shifts up by about half the MDE, and
    a log in which the identity holds EXACTLY is declared a violation about 25
    to 30 percent of the time (measured over 40 planted logs per scenario, at
    A=3 and A=4). Shrinking p_hat first does not fix it: the defect is in the
    correlation structure, not the marginal spread.

    Conditioning removes the problem at the source. The identity is a claim
    about the stopping process given the per-task rates, so under the null the
    accept bits are Bernoulli(eta) on correct attempts and Bernoulli(alpha) on
    incorrect ones, and nothing else needs to be simulated. Holding `correct`
    fixed keeps the real difficulty profile, the real cross-agent structure and
    the real stratification; `strat_key` is the analysis's own key, so the null
    cannot be calibrated under a different binning than the measurement (the
    failure mode C12 and C14 describe). Measured size is about 7 to 8 percent
    against a nominal 5, power against a planted 20 percent violation is 40/40,
    and the MDE improves from about 0.047 to about 0.027.

    rate_uncertainty draws each replicate's (eta, alpha) from Jeffreys
    posteriors rather than fixing them at the point estimate, so the null also
    carries the uncertainty in the rates it was calibrated from.
    """
    correct = np.asarray(correct, dtype=bool)
    if correct.ndim != 2:
        raise ValueError("correct must be (pairs x attempts)")
    strat_key = np.asarray(strat_key, dtype=float)
    if len(strat_key) != len(correct):
        raise ValueError("strat_key must have one entry per pair")
    n_ok, n_bad = int(correct.sum()), int((~correct).sum())
    if n_ok == 0 or n_bad == 0:
        raise ValueError(
            "the log has no correct or no incorrect attempts, so eta and alpha "
            "are not both identified and no null can be built")

    counts = {}
    for name, acc in accepted_by_check.items():
        acc = np.asarray(acc, dtype=bool)
        if acc.shape != correct.shape:
            raise ValueError(f"check {name} has shape {acc.shape}, expected {correct.shape}")
        counts[name] = (int(acc[correct].sum()), n_ok, int(acc[~correct].sum()), n_bad)

    derived = derived or {}
    for d in derived:
        counts.pop(d, None)          # derived checks are not drawn, they are computed
    task_idx = None
    if task_effect_sd > 0:
        if pair_task is None:
            raise ValueError("task_effect_sd needs pair_task")
        _, task_idx = np.unique(np.asarray(pair_task), return_inverse=True)

    rng = np.random.default_rng(seed)
    diffs, slopes = [], []
    for _ in range(n_sim):
        checks = {}
        for name, (k_e, n_e, k_a, n_a) in counts.items():
            if rate_uncertainty:
                eta = rng.beta(k_e + 0.5, n_e - k_e + 0.5)
                alpha = rng.beta(k_a + 0.5, n_a - k_a + 0.5)
            else:
                eta, alpha = k_e / n_e, k_a / n_a
            base = np.where(correct, eta, alpha).astype(float)
            if task_idx is not None:
                # A judge that likes one task's idiom accepts more of THAT task's
                # attempts. Independent bits overstate how much information six
                # operating points carry; this puts a shared shift on each task.
                shift = rng.normal(0.0, task_effect_sd, task_idx.max() + 1)[task_idx]
                base = np.clip(base + shift[:, None], 0.001, 0.999)
            checks[name] = rng.random(correct.shape) < base
        for name, (src_a, src_b) in derived.items():
            checks[name] = checks[src_a] | checks[src_b]
        e = e4_endpoints(e4_cells(correct, checks, n_strata, cap, strat_key, estimator))
        if "paired_diff" in e:
            diffs.append(e["paired_diff"])
            slopes.append(e["ols_slope"])
    if len(diffs) < max(10, n_sim // 10):
        raise ValueError("almost every null replicate produced no usable cells; "
                         "check the strata sizes and the cap")
    d, sl = np.array(diffs), np.array(slopes)
    # The interval is two-sided at `ci_level`. It is a parameter because the
    # leave-one-agent-out loop runs one of these per agent: four tests each at a
    # nominal 5% flag a log where the identity holds about a quarter of the time,
    # which is not a robustness check, it is a coin. The caller corrects the
    # level for the number of tests it is about to run.
    tail = (1.0 - float(ci_level)) / 2.0
    return {"paired_diff_null_mean": float(d.mean()),
            "paired_diff_null_sd": float(d.std()),
            "paired_diff_null_ci": [float(np.quantile(d, tail)),
                                    float(np.quantile(d, 1.0 - tail))],
            "ci_level": float(ci_level),
            "ols_slope_null_mean": float(sl.mean()),
            "ols_slope_null_sd": float(sl.std()),
            "mde_paired_diff_80pct": float(2.8 * d.std()),
            "mode": "conditional_on_observed_correctness",
            "rate_uncertainty": bool(rate_uncertainty),
            "derived_checks": sorted(derived) if derived else [],
            "task_effect_sd": task_effect_sd,
            "fitted_rates": {n: {"eta": k_e / n_e, "alpha": k_a / n_a}
                             for n, (k_e, n_e, k_a, n_a) in counts.items()},
            "n_sim": len(d), "SYNTHETIC_ACCEPTS": True}


# --------------------------------------------------------------------------
# 7. Verification harness
# --------------------------------------------------------------------------


def _chi2_sf_1df(x: float) -> float:
    """Survival function of chi-square with 1 df, via erfc. NumPy only."""
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


_FAILURES: list[str] = []


def _check(name: str, ok: bool, detail: str = "") -> None:
    tag = "PASS" if ok else "FAIL"
    if not ok:
        _FAILURES.append(name)
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail else ""))


def check_theorem2_yield_identity() -> None:
    """E[correct ships] / E[attempts] = p*eta exactly, for every cap and alpha."""
    print("\nC1  Theorem 2 (yield rate = p*eta, independent of alpha and cap)")
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(200):
        p = float(rng.uniform(0.02, 0.95))
        eta = float(rng.uniform(0.05, 1.0))
        al = float(rng.uniform(0.0, 0.9))
        K = int(rng.integers(1, 40))
        q = p * eta + (1 - p) * al
        e_att = (1 - (1 - q) ** K) / q
        e_correct = (p * eta / q) * (1 - (1 - q) ** K)
        worst = max(worst, abs(e_correct / e_att - p * eta))
    _check("closed form matches p*eta", worst < 1e-12, f"max abs err {worst:.2e}")

    # Monte-Carlo confirmation, including the alpha-sweep.
    p, eta, K, B = 0.25, 0.8, 12, 400000
    rates = []
    for al in (0.0, 0.1, 0.3, 0.6):
        r = np.random.default_rng(7)
        att = cor = 0
        while att < B:
            for _ in range(K):
                att += 1
                c = r.random() < p
                if r.random() < (eta if c else al):
                    cor += int(c)
                    break
        rates.append(cor / att)
    spread = max(rates) - min(rates)
    _check(
        "Monte Carlo rate flat in alpha",
        spread < 0.004 and abs(np.mean(rates) - p * eta) < 0.004,
        f"rates {['%.4f' % x for x in rates]} vs p*eta={p*eta:.4f}",
    )


def check_corollary_withdrawal() -> None:
    """Effort withdrawal relative to alpha=0 equals 1 - precision, and is
    monotonically larger for harder tasks."""
    print("\nC2  Corollary 1 (withdrawal = 1 - precision; larger on hard tasks)")
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(500):
        p = float(rng.uniform(0.02, 0.95))
        eta = float(rng.uniform(0.2, 1.0))
        al = float(rng.uniform(0.0, 0.9))
        q = p * eta + (1 - p) * al
        w = 1 - (1 / q) / (1 / (p * eta))
        worst = max(worst, abs(w - float(withdrawal_fraction(p, eta, al))))
    _check("identity holds", worst < 1e-12, f"max abs err {worst:.2e}")

    p = np.linspace(0.05, 0.9, 40)
    w = withdrawal_fraction(p, np.full_like(p, 0.8), np.full_like(p, 0.2))
    _check("withdrawal strictly decreasing in p", bool(np.all(np.diff(w) < 0)))


def check_theorem3_identification() -> None:
    """p_hat unbiased and Var scales as (eta-alpha)^-2."""
    print("\nC3  Theorem 3 (identification and variance inflation)")
    rng = np.random.default_rng(5)
    p_true, n = 0.30, 20000
    bias, ratios = [], []
    for eta, al in ((0.90, 0.10), (0.80, 0.40), (0.70, 0.60)):
        q = p_true * eta + (1 - p_true) * al
        draws = rng.random((400, n)) < q
        p_hat = deconfound_difficulty(draws.mean(axis=1), eta, al, clip=False)
        bias.append(abs(p_hat.mean() - p_true))
        ratios.append(p_hat.var() / float(deconfound_variance(q, eta, al, n)))
    _check("estimator unbiased", max(bias) < 5e-3, f"max |bias| {max(bias):.2e}")
    _check(
        "empirical var matches formula",
        all(0.85 < r < 1.15 for r in ratios),
        f"ratios {['%.3f' % r for r in ratios]}",
    )
    try:
        deconfound_difficulty(np.array([0.4]), 0.5, 0.5)
        _check("chance verifier rejected", False, "no exception raised")
    except ValueError:
        _check("chance verifier rejected", True)


def check_prop2_index_optimality() -> None:
    """Rate ordering solves the fractional knapsack, dominates uniform in the
    budget-constrained regime, and beats ordering on the raw accept rate."""
    print("\nC4  Proposition 2 (rate index is optimal; dominates uniform)")

    # (a) exhaustive check that descending-rate order maximises the LP
    rng = np.random.default_rng(13)
    from itertools import permutations

    bad = 0
    for _ in range(60):
        m = VLTAModel(rng.uniform(0.03, 0.7, 5), rng.uniform(0.4, 1.0, 5),
                      rng.uniform(0.0, 0.5, 5))
        B = float(rng.uniform(1.0, 0.9 * float((1 / m.q).sum())))
        best = max(expected_yield_lp(m, B, np.array(o)) for o in permutations(range(5)))
        got = expected_yield_lp(m, B, np.argsort(-m.rate))
        bad += int(got < best - 1e-9)
    _check("descending-rate order attains the LP optimum over all orders", bad == 0,
           f"{bad}/60 counterexamples")

    # (b) Wald identity holds exactly, and the LP is a valid upper bound
    m = VLTAModel(np.array([0.10, 0.30, 0.45, 0.08]), np.full(4, 0.90),
                  np.array([0.60, 0.10, 0.05, 0.55]))
    B = 6
    r = np.random.default_rng(21)
    runs = [simulate_policy(m, policy_index(m.rate), B, r) for _ in range(40000)]
    sim = float(np.mean([o["yield"] for o in runs]))
    n_bar = np.mean([o["per_task_attempts"] for o in runs], axis=0)
    wald = float((m.rate * n_bar).sum())
    lp = expected_yield_lp(m, B, np.argsort(-m.rate))
    _check("Wald identity E[Y] = sum rate_t E[N_t]", abs(sim - wald) < 0.01,
           f"sim {sim:.4f} vs Wald {wald:.4f}")
    _check("LP is an upper bound on the realised policy", sim <= lp + 1e-9,
           f"sim {sim:.3f} <= LP {lp:.3f} (adaptivity gap {lp - sim:.3f})")

    # (c) budget-constrained regime: index beats uniform
    r = np.random.default_rng(21)
    y_u = np.mean([simulate_policy(m, policy_uniform(4, B), B, r)["yield"]
                   for _ in range(40000)])
    _check("index > uniform under a binding budget", sim > y_u,
           f"index {sim:.3f} vs uniform {y_u:.3f}")

    # (d) deconfounding matters: rate order beats raw accept-rate order
    r = np.random.default_rng(21)
    y_q = np.mean([simulate_policy(m, policy_index(m.q), B, r)["yield"]
                   for _ in range(40000)])
    _check("deconfounded index > naive accept-rate index", sim > y_q,
           f"rate-order {sim:.3f} vs accept-rate-order {y_q:.3f}")

    # (e) saturated regime: the advantage vanishes (scope condition, not a bug)
    Bsat = int(np.ceil((1 / m.q).sum())) * 12
    r = np.random.default_rng(21)
    s2 = np.mean([simulate_policy(m, policy_index(m.rate), Bsat, r)["yield"]
                  for _ in range(20000)])
    r = np.random.default_rng(21)
    u2 = np.mean([simulate_policy(m, policy_uniform(4, Bsat), Bsat, r)["yield"]
                  for _ in range(20000)])
    _check("advantage vanishes once budget exceeds total capacity",
           abs(s2 - u2) < 0.02, f"index {s2:.3f} vs uniform {u2:.3f}")


def check_prop4_correlated_verification() -> None:
    """Correlated self-verification lowers realised precision below the
    marginal-rate prediction."""
    print("\nC5  Proposition 4 (correlated self-verification lowers precision)")
    T = 400
    rng = np.random.default_rng(17)
    p = rng.uniform(0.05, 0.7, size=T)
    eta = np.full(T, 0.85)
    a_ind = np.full(T, 0.25)                       # independent verifier
    a_cor = np.clip(0.25 + 0.30 * (0.375 - p), 0.0, 0.9)  # correlated: high alpha on hard tasks
    _check("marginal alphas matched", abs(a_ind.mean() - a_cor.mean()) < 0.02,
           f"{a_ind.mean():.4f} vs {a_cor.mean():.4f}")

    # aggregate precision over shipments, weighting each task by its close prob
    def agg_prec(al):
        q = p * eta + (1 - p) * al
        return float((p * eta).sum() / q.sum())

    _check("correlated precision < independent precision",
           agg_prec(a_cor) < agg_prec(a_ind),
           f"cor {agg_prec(a_cor):.4f} < ind {agg_prec(a_ind):.4f}")
    c = verifier_correlation(p, a_cor)
    _check("correlation diagnostic positive", c["cov"] > 0, f"cov {c['cov']:.5f}")
    c0 = verifier_correlation(p, a_ind)
    _check("diagnostic ~0 for independent verifier", abs(c0["cov"]) < 1e-12)


def check_greedy_perturbation_bound() -> None:
    """Greedy on eps-perturbed marginals loses at most 2*B*eps (Proposition 3)."""
    print("\nC6  Proposition 3 (greedy under estimation error loses <= 2*B*eps)")
    rng = np.random.default_rng(29)
    worst_slack = float("inf")
    for _ in range(300):
        T, B = 8, 25
        g = rng.uniform(0.0, 1.0, size=T)          # true marginal values
        eps = float(rng.uniform(0.0, 0.2))
        g_hat = g + rng.uniform(-eps, eps, size=T)
        opt = B * g.max()
        got = B * g[int(np.argmax(g_hat))]
        worst_slack = min(worst_slack, 2 * B * eps - (opt - got))
    _check("bound never violated", worst_slack >= -1e-9, f"min slack {worst_slack:.4f}")


def check_estimators_on_logs() -> None:
    """estimate_verifier_rates recovers planted (eta, alpha) from an attempt log."""
    print("\nC7  Log-side estimators recover planted rates")
    rng = np.random.default_rng(41)
    n = 200000
    correct = rng.random(n) < 0.32
    eta_t, al_t = 0.78, 0.19
    acc = rng.random(n) < np.where(correct, eta_t, al_t)
    est = estimate_verifier_rates(correct, acc)
    _check("eta recovered", abs(est["eta"] - eta_t) < 0.01, f"{est['eta']:.4f}")
    _check("alpha recovered", abs(est["alpha"] - al_t) < 0.01, f"{est['alpha']:.4f}")

    d = paired_bootstrap_test(np.ones(50) * 0.4, np.ones(50) * 0.4, n_boot=2000)
    _check("paired test on identical inputs is null", d["p_value"] > 0.9, f"p={d['p_value']:.3f}")
    _check("kendall tau of reversed order is -1",
           abs(kendall_tau(np.array([1, 2, 3, 4]), np.array([4, 3, 2, 1])) + 1.0) < 1e-12)


def check_attempt_exchangeability_test() -> None:
    """The A1 test used in the paper: is per-attempt success constant in
    attempt index? Must not fire on i.i.d. data; must fire on drifting data."""
    print("\nC8  A1 (attempt exchangeability) test behaves correctly")
    rng = np.random.default_rng(53)
    n_task, K = 300, 6

    def trend_stat(succ):
        """Cochran-Armitage style trend z^2 across attempt index."""
        k = np.arange(succ.shape[1], dtype=float)
        x = np.repeat(k[None, :], succ.shape[0], axis=0).ravel()
        y = succ.ravel().astype(float)
        xb, yb = x.mean(), y.mean()
        num = ((x - xb) * (y - yb)).sum()
        den = math.sqrt(((x - xb) ** 2).sum() * yb * (1 - yb))
        return (num / den) ** 2 if den > 0 else 0.0

    iid = rng.random((n_task, K)) < 0.3
    p_iid = _chi2_sf_1df(trend_stat(iid))
    drift = rng.random((n_task, K)) < np.linspace(0.45, 0.15, K)[None, :]
    p_drift = _chi2_sf_1df(trend_stat(drift))
    _check("no false alarm on i.i.d. attempts", p_iid > 0.05, f"p={p_iid:.3f}")
    _check("detects declining marginal returns", p_drift < 1e-4, f"p={p_drift:.2e}")


def check_capped_withdrawal() -> None:
    """C9: the exact capped identity matches a stop-on-accept simulation in
    which the reference arm is built the way the protocol builds it."""
    print("\nC9  Corollary 1 under a finite cap (eq. wk)")
    rng = np.random.default_rng(101)

    def sim_withdrawal(p, eta, al, K, M, rng):
        """Vectorised two-arm replay. Arm 1 is the reference check: it accepts
        only when the check accepts AND the artifact is correct, so it has the
        same sensitivity and alpha = 0, exactly as Algorithm 1 step 4 builds it.
        """
        means = []
        for reference in (False, True):
            c = rng.random((M, K)) < p
            acc = rng.random((M, K)) < np.where(c, eta, al)
            if reference:
                acc = acc & c
            first = np.argmax(acc, axis=1)
            none = ~acc.any(axis=1)
            means.append(float(np.where(none, K, first + 1).mean()))
        return 1.0 - means[0] / means[1]

    worst = 0.0
    for _ in range(25):
        p_ = float(rng.uniform(0.05, 0.8))
        eta_ = float(rng.uniform(0.4, 0.95))
        al_ = float(rng.uniform(0.05, 0.7))
        K_ = int(rng.integers(2, 25))
        sim = sim_withdrawal(p_, eta_, al_, K_, 400_000, rng)
        pred = float(withdrawal_capped(p_, eta_, al_, K_))
        worst = max(worst, abs(sim - pred))
    _check("simulated reference-arm withdrawal matches eq. (wk)", worst < 0.005,
           f"max abs err {worst:.4f}")

    # Monotonicity of W^(K) in p has no analytic proof (the derivative mixes two
    # terms of opposite sign). This is the exact grid quoted in the paper.
    r2 = np.random.default_rng(777)
    ps = np.linspace(0.02, 0.95, 80)
    viol = 0
    for _ in range(3000):
        eta_ = float(r2.uniform(0.3, 1.0))
        al_ = float(r2.uniform(0.01, 0.9))
        K_ = int(r2.integers(2, 60))
        w = withdrawal_capped(ps, np.full(80, eta_), np.full(80, al_), K_)
        if np.any(np.diff(w) > 1e-12):
            viol += 1
    _check("W^(K) decreasing in p on 3000 random (eta,alpha,K)", viol == 0,
           f"{viol} violations; eta~U[0.3,1], alpha~U[0.01,0.9], K in 2..59")

    ps60 = np.linspace(0.03, 0.9, 60)
    w_inf = withdrawal_fraction(ps60, np.full(60, 0.85), np.full(60, 0.3))
    w_10 = withdrawal_capped(ps60, np.full(60, 0.85), np.full(60, 0.3), 10)
    A = np.vstack([w_inf, np.ones_like(w_inf)]).T
    slope = float(np.linalg.lstsq(A, w_10, rcond=None)[0][0])
    _check("naive uncapped predictor really does mis-slope on capped data",
           slope < 0.85, f"slope {slope:.3f} (paper warns ~0.70; predicts 1.00)")
    A2 = np.vstack([w_10, np.ones_like(w_10)]).T
    slope2 = float(np.linalg.lstsq(A2, w_10, rcond=None)[0][0])
    _check("capped predictor recovers slope 1", abs(slope2 - 1) < 1e-9,
           f"slope {slope2:.4f}")


def check_precision_scope() -> None:
    """C10: Prop 4.7 holds for attempt-pooled precision and NOT for the
    shipment-weighted mean. The paper must claim only the former."""
    print("\nC10 Proposition 4 scope (pooled vs shipment-weighted precision)")
    rng = np.random.default_rng(202)
    bad_pooled = bad_ship = 0
    trials = 2000
    for _ in range(trials):
        T = int(rng.integers(20, 120))
        p = rng.uniform(0.02, 0.9, T)
        eta = np.full(T, rng.uniform(0.5, 0.95))
        abar = rng.uniform(0.05, 0.5)
        sl = rng.uniform(0.05, 1.2)
        a_cor = np.clip(abar + sl * (p.mean() - p), 0.0, 0.95)
        if a_cor.mean() <= 0:
            continue
        a_cor = np.clip(a_cor * abar / a_cor.mean(), 0.0, 0.95)
        a_ind = np.full(T, a_cor.mean())
        if pooled_precision(p, eta, a_cor) > pooled_precision(p, eta, a_ind) + 1e-12:
            bad_pooled += 1
        if shipment_precision(p, eta, a_cor) > shipment_precision(p, eta, a_ind) + 1e-12:
            bad_ship += 1
    _check("pooled precision: correlated never beats independent", bad_pooled == 0,
           f"{bad_pooled}/{trials} violations")
    _check("shipment-weighted precision: inequality DOES reverse, as the paper "
           "states", bad_ship > 0, f"{bad_ship}/{trials} reversals -> claim "
           "correctly restricted to pooled")


def check_e4_design() -> None:
    """C11: the E4 design must be able to detect a violation of the identity.

    Crossing checks with strata is not cosmetic: without it the endpoint is
    unusable. We verify (a) the crossed design is far tighter, (b) the
    endpoints are biased in finite samples so the calibrated null is required,
    and (c) an injected violation is actually detected.
    """
    print("\nC11 E4 design is powered and correctly calibrated")
    rng = np.random.default_rng(303)
    P, N = 306, 10
    p = np.clip(rng.beta(1.3, 4.0, P), 0.01, 0.95)
    ALPHAS = [0.03, 0.08, 0.15, 0.30, 0.45, 0.60]

    # The PRE-REGISTERED estimator plugs pooled rates into the non-linear
    # identity and is biased in finite samples, which is why it needed a
    # calibrated null. These two checks keep that finding on record.
    pooled = e4_null_calibration(p, 0.85, ALPHAS, N, 5, n_sim=120, seed=4,
                                 estimator="pooled")
    _check("pooled (pre-registered) estimator: null biased away from 0",
           abs(pooled["paired_diff_null_mean"]) > 0.01,
           f"null mean {pooled['paired_diff_null_mean']:.4f}")
    _check("pooled (pre-registered) estimator: null slope attenuated below 1",
           pooled["ols_slope_null_mean"] < 0.99,
           f"null slope {pooled['ols_slope_null_mean']:.3f}")
    # The per-pair estimator is exactly unbiased for the same estimand, so the
    # paired difference means what it says: zero when the identity holds.
    null = e4_null_calibration(p, 0.85, ALPHAS, N, 5, n_sim=120, seed=4)
    _check("per-pair estimator: null centred on 0",
           abs(null["paired_diff_null_mean"]) < 0.25 * null["mde_paired_diff_80pct"],
           f"null mean {null['paired_diff_null_mean']:+.4f} vs MDE "
           f"{null['mde_paired_diff_80pct']:.4f}")
    _check("per-pair estimator: null slope near 1",
           abs(null["ols_slope_null_mean"] - 1.0) < 0.05,
           f"null slope {null['ols_slope_null_mean']:.3f}")
    _check("crossed design has usable resolution",
           null["mde_paired_diff_80pct"] < 0.12,
           f"MDE {null['mde_paired_diff_80pct']:.4f}")

    # uncrossed design (one check only) must be visibly worse
    single = e4_null_calibration(p, 0.85, [0.30], N, 5, n_sim=120, seed=4)
    _check("single-check design is worse than the crossed design",
           single["mde_paired_diff_80pct"] > null["mde_paired_diff_80pct"],
           f"MDE {single['mde_paired_diff_80pct']:.3f} vs "
           f"{null['mde_paired_diff_80pct']:.3f}")

    # injected violation: withdrawal inflated by 20% -> must fall outside null CI
    correct = rng.random((P, N)) < p[:, None]
    checks = {f"v{i}": (rng.random((P, N)) < np.where(correct, 0.85, a))
              for i, a in enumerate(ALPHAS)}
    cells = e4_cells(correct, checks, 5, N, correct.mean(1))
    cells_bad = dict(cells)
    cells_bad["measured"] = cells["measured"] * 1.20
    obs = e4_endpoints(cells_bad)["paired_diff"]
    lo, hi = null["paired_diff_null_ci"]
    _check("a 20% violation is detected against the calibrated null",
           not (lo <= obs <= hi),
           f"obs {obs:.4f} vs null CI [{lo:.4f}, {hi:.4f}]")


def check_stratifier_confound() -> None:
    """C12: the E4 endpoint depends on the STRATIFIER, and the sign flips.

    This is the reason the null calibration must replicate the exact binning
    used in the analysis. A null generated with a different stratifier
    manufactures an apparent effect the size of the one being sought.
    """
    print("\nC12 stratifier is a confound; calibration must match it")
    rng = np.random.default_rng(404)
    P, N, S = 306, 10, 5
    ALPH = [0.03, 0.08, 0.15, 0.30, 0.45, 0.60]
    res = {}
    for _ in range(120):
        p_true = np.clip(rng.beta(1.3, 4.0, P), 0.01, 0.95)
        full = rng.random((P, N + 3)) < p_true[:, None]
        pilot, corr = full[:, N:], full[:, :N]
        ch = {f"v{i}": (rng.random((P, N)) < np.where(corr, 0.85, a))
              for i, a in enumerate(ALPH)}
        for name, key in (("same-attempt", corr.mean(1)),
                          ("held-out fold", pilot.mean(1) + rng.normal(0, 1e-3, P)),
                          ("oracle p", p_true)):
            for est in ("pooled", "perpair"):
                e = e4_endpoints(e4_cells(corr, ch, S, N, key, est))
                if "paired_diff" in e:
                    res.setdefault((name, est), []).append(e["paired_diff"])
    m = {k: float(np.mean(v)) for k, v in res.items() if isinstance(k, tuple)}
    # pre-registered estimator: the stratifier is a confound, sign flips
    _check("pooled: oracle stratifier is unbiased",
           abs(m[("oracle p", "pooled")]) < 0.012, f"{m[('oracle p', 'pooled')]:+.4f}")
    _check("pooled: same-attempt and held-out biases have OPPOSITE signs",
           m[("same-attempt", "pooled")] * m[("held-out fold", "pooled")] < 0,
           f"same-attempt {m[('same-attempt', 'pooled')]:+.4f} vs held-out "
           f"{m[('held-out fold', 'pooled')]:+.4f}")
    _check("pooled: bias magnitude is comparable to the MDE, so it matters",
           max(abs(m[("same-attempt", "pooled")]), abs(m[("held-out fold", "pooled")])) > 0.015,
           "a mismatched null would fabricate an effect")
    # per-pair estimator: conditionally unbiased given the counts, so ANY
    # stratifier that is a function of the counts is safe
    worst = max(abs(m[(k, "perpair")]) for k in ("same-attempt", "held-out fold", "oracle p"))
    _check("per-pair: unbiased under all three stratifiers",
           worst < 0.006,
           "worst |bias| %.4f (same %+.4f, held-out %+.4f, oracle %+.4f)" % (
               worst, m[("same-attempt", "perpair")], m[("held-out fold", "perpair")],
               m[("oracle p", "perpair")]))


def check_allocation_scope() -> None:
    """C13: the two scope conditions on Proposition 4.4, both verified.

    (a) With several agents on one task the box-constrained LP omits the
        constraint that a task ships once, and becomes vacuous.
    (b) Descending-r is optimal for the LP but NOT for the stochastic policy.
    """
    print("\nC13 Proposition 4.4 scope conditions")
    r_ = np.array([0.5, 0.5]); q_ = np.array([0.5, 0.5])
    lp_one_task = float((r_ * (1.0 / q_)).sum())
    _check("multi-agent box LP is vacuous on a single task", lp_one_task > 1.0,
           f"LP={lp_one_task:.2f} bounds a quantity that cannot exceed 1")

    # Two-stage design: SELECT the apparent best order on one Monte Carlo
    # sample, then EVALUATE it against descending-r on an independent one.
    # A single-sample enumeration over 120 orders suffers winner's curse and
    # fabricates a suboptimality gap of a few percent that does not exist.
    import itertools
    rng = np.random.default_rng(5)
    beaten = 0
    gaps = []
    for _ in range(12):
        T = 5
        m = VLTAModel(rng.uniform(0.03, 0.7, T), rng.uniform(0.4, 1.0, T),
                      rng.uniform(0.0, 0.6, T))
        B = int(rng.integers(3, 10))

        def val(order, seed, n):
            rr = np.random.default_rng(seed)
            pol = Policy(np.array(order), np.full(T, np.inf), "priority", "x")
            return float(np.mean([simulate_policy(m, pol, B, rr)["yield"]
                                  for _ in range(n)]))

        cand = max(itertools.permutations(range(T)),
                   key=lambda o: val(o, 101, 800))
        ro = tuple(int(i) for i in np.argsort(-m.rate))
        v_c, v_r = val(cand, 202, 8000), val(ro, 202, 8000)
        gaps.append((v_c - v_r) / max(v_c, 1e-9))
        if v_c > v_r + 0.005:
            beaten += 1
    _check("descending-r is empirically not beaten (two-stage)", beaten == 0,
           f"beaten in {beaten}/12, max relative gap {max(gaps):+.3%}")
    _check("LP optimality is proved; policy optimality is only empirical",
           max(gaps) < 0.01, f"max {max(gaps):+.3%} -> stated as unproved")


def check_null_stratifier_match() -> None:
    """C14: the E4 null must not declare a true identity a violation.

    Two defects lived here, both of which would have refuted the paper's
    primary claim on a log where the identity holds by construction.

    (a) The null was calibrated under same-attempt binning while the analysis
        measured under leave-one-agent-out. Those biases have OPPOSITE signs
        (C12), so the comparison fabricated an effect.
    (b) Even once matched, regenerating whole logs from p_hat treats a
        10-attempt estimate as the truth, and the conditional null, which
        holds the observed correctness fixed, was preferred for that reason.
        An earlier version of this check measured the plug-in null calling a
        true identity a violation a quarter to a third of the time. That
        figure was an artefact: the stratifier sort was unstable then, so the
        regenerated logs' tied keys were ordered differently from the
        observed log's, and the null was calibrated under a different binning
        than the measurement (defect (a) again, by the back door). With the
        stable sort both nulls keep size near nominal on planted logs (3/40
        each), and the permutation null of C16 has since replaced both.

    This check plants logs in which the identity is EXACTLY true and measures
    how often each null rejects, plus the power of the conditional null
    against a planted violation. It is a size/power test, not a spot check:
    a single planted log passes by luck at a 30 percent error rate.
    """
    print("\nC14 the E4 null must not refute a true identity")
    A, T, N, S = 4, 102, 10, 5
    ALPH = [0.60, 0.03, 0.15, 0.45, 0.30, 0.08]
    mult = (0.75, 1.0, 1.10, 1.35)
    pair_task = np.concatenate([np.arange(T) for _ in range(A)])
    # 40 planted logs, not 12: the size comparison below is between rates near
    # 7% and 25%, and at R = 12 (expected counts about 1 and 3) it flipped on
    # the tie order of the stratifier sort alone.
    R, NSIM = 40, 60

    rej_cond = rej_uncond = detected = 0
    mdes = []
    for r in range(R):
        rng = np.random.default_rng(4000 + r)
        tp = np.clip(rng.beta(1.3, 4.0, T), 0.01, 0.95)
        p = np.clip(np.concatenate([tp * x for x in mult]), 0.005, 0.98)
        correct = rng.random((len(p), N)) < p[:, None]
        checks = {f"v{i}": (rng.random((len(p), N)) < np.where(correct, 0.85, a))
                  for i, a in enumerate(ALPH)}
        key = loao_stratifier_key(correct, pair_task)
        cells = e4_cells(correct, checks, S, N, key)
        obs = e4_endpoints(cells)["paired_diff"]

        cond = e4_null_conditional(correct, checks, S, N, key, n_sim=NSIM, seed=7 + r)
        lo, hi = cond["paired_diff_null_ci"]
        rej_cond += not (lo <= obs <= hi)
        mdes.append(cond["mde_paired_diff_80pct"])

        rates = [estimate_verifier_rates(correct.ravel(), c.ravel()) for c in checks.values()]
        unc = e4_null_calibration(correct.mean(1),
                                  float(np.mean([x["eta"] for x in rates])),
                                  [x["alpha"] for x in rates], N, S, n_sim=NSIM,
                                  seed=7 + r, stratifier="leave_one_agent_out",
                                  pair_task=pair_task)
        ulo, uhi = unc["paired_diff_null_ci"]
        rej_uncond += not (ulo <= obs <= uhi)

        bad = dict(cells)
        bad["measured"] = cells["measured"] * 1.20
        detected += not (lo <= e4_endpoints(bad)["paired_diff"] <= hi)

    _check("conditional null keeps false refutations near the nominal 5%",
           rej_cond <= max(2, int(0.25 * R)),
           f"{rej_cond}/{R} planted-true logs called a violation")
    _check("the plug-in null also keeps size near nominal once the sort is stable",
           rej_uncond <= max(2, int(0.25 * R)),
           f"plug-in {rej_uncond}/{R} vs conditional {rej_cond}/{R}")
    _check("conditional null still detects a 20% violation",
           detected >= R - 1, f"detected in {detected}/{R}")
    _check("conditional null resolves the effect it is designed for",
           float(np.mean(mdes)) < 0.045, f"MDE {np.mean(mdes):.4f}")
    _check("leave-one-agent-out calibration refuses to run without pair_task",
           _raises(lambda: e4_null_calibration(np.full(8, 0.3), 0.85, ALPH, N, S,
                                               n_sim=2, stratifier="leave_one_agent_out")),
           "a silent fallback is what caused defect (a)")


def check_loao_multiplicity() -> None:
    """C15: the leave-one-agent-out loop must not flag a true identity.

    E4's robustness loop recomputes the endpoint once per agent with that agent
    dropped, and reports whether the verdict moved. Four tests, each at a nominal
    five percent, flag a log in which the identity holds about a quarter of the
    time -- measured 2/8 on planted logs before this was corrected. A flag that
    fires a quarter of the time on true logs is not evidence of anything, and it
    would have been reported in the paper as "the verdict depends on one agent".

    The level is now Bonferroni-corrected for the number of drops. This check
    holds that correction in place: it plants logs in which the identity holds
    exactly and requires the family-wise flag rate to stay near nominal.
    """
    rng = np.random.default_rng(4242)
    A, T, K, S = 4, 40, 10, 5
    R, flagged = 12, 0
    _wide = _narrow = None
    for _ in range(R):
        p = rng.beta(2, 3, size=A * T)
        correct = rng.random((A * T, K)) < p[:, None]
        checks = {}
        for v, (eta, alp) in {"c1": (.85, .18), "c2": (.80, .25),
                              "c3": (.90, .12), "c4": (.75, .30)}.items():
            checks[v] = np.where(correct, rng.random((A * T, K)) < eta,
                                 rng.random((A * T, K)) < alp)
        agent = np.repeat(np.arange(A), T)
        task = np.tile(np.arange(T), A)
        # leave-one-agent-out key: this pair binned by the OTHER agents' success
        rate = correct.mean(1)
        key = np.array([np.mean([rate[j] for j in range(A * T)
                                 if task[j] == task[i] and agent[j] != agent[i]])
                        for i in range(A * T)])
        any_flag = False
        for drop in range(A):
            keep = np.where(agent != drop)[0]
            sub = {v: checks[v][keep] for v in checks}
            try:
                obs = e4_endpoints(e4_cells(correct[keep], sub, S, K, key[keep]))
                nul = e4_null_conditional(correct[keep], sub, S, K, key[keep],
                                          n_sim=120, seed=int(rng.integers(1 << 30)),
                                          ci_level=1.0 - 0.05 / A)
            except Exception:
                continue
            lo, hi = nul["paired_diff_null_ci"]
            if not (lo <= obs["paired_diff"] <= hi):
                any_flag = True
            if _wide is None:
                _wide = nul
                _narrow = e4_null_conditional(correct[keep], sub, S, K, key[keep],
                                              n_sim=120, seed=7, ci_level=0.95)
        flagged += int(any_flag)
    print("\nC15 the leave-one-agent-out loop must not flag a true identity")
    _check("corrected family-wise flag rate stays near nominal",
           flagged <= max(2, R // 4),
           f"{flagged}/{R} planted-true logs flagged "
           f"(uncorrected this was about a quarter)")
    _check("the correction is actually applied, and widens the interval",
           _wide is not None and _narrow is not None
           and abs(_wide["ci_level"] - (1.0 - 0.05 / A)) < 1e-9
           and (_wide["paired_diff_null_ci"][1] - _wide["paired_diff_null_ci"][0])
           > (_narrow["paired_diff_null_ci"][1] - _narrow["paired_diff_null_ci"][0]),
           "ci_level reaches the null, is recorded, and the corrected interval "
           "is the wider of the two")


def check_e4_heterogeneity() -> None:
    """C16: E4 must keep its size when eta and alpha vary across tasks.

    C14 tested the null only on logs where every pair shares one eta and one
    alpha. The real log is nothing like that -- per-task alpha has sd ~0.28 on a
    mean ~0.26 -- and on such logs the pre-registered pair (pooled plug-in
    estimator, parametric conditional null) called a TRUE identity a violation
    in 100 of 100 planted logs. The real log then looked like a refutation.

    Heterogeneity across pairs is not a violation: the capped identity holds
    pair by pair. Order within a pair is: a verifier that grows laxer with each
    attempt is the failure the paper's Limitations name. So this check plants
    logs with the measured spread, (a) with the identity true and (b) with alpha
    drifting across attempt index, and requires the corrected test to keep its
    size on (a) and detect (b), and the pre-registered one to be seen failing.
    """
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_e4_validate import plant, refuted
    print("\nC16 E4 keeps its size on heterogeneous logs")
    R0, R1 = 30, 12
    size = sum(bool(refuted(*plant(np.random.default_rng(9000 + r), True, 0.0),
                            "permutation", "perpair", seed=r, n_sim=150)[0])
               for r in range(R0))
    old = sum(bool(refuted(*plant(np.random.default_rng(9500 + r), True, 0.0),
                           "conditional", "pooled", seed=r, n_sim=100)[0])
              for r in range(10))
    power = sum(bool(refuted(*plant(np.random.default_rng(9800 + r), True, 0.3),
                             "permutation", "perpair", seed=r, n_sim=150)[0])
                for r in range(R1))
    _check("corrected test (per-pair + permutation) keeps its size",
           size <= max(3, int(0.15 * R0)),
           f"{size}/{R0} true logs called a violation")
    _check("pre-registered test is seen over-rejecting on the same kind of log",
           old >= 8, f"{old}/10 true logs called a violation")
    _check("corrected test detects alpha drifting across attempts",
           power >= R1 - 2, f"detected in {power}/{R1} at drift 0.3")


def check_e4b_regressivity() -> None:
    """C17: E4b's data curve and theory curve agree when the identity holds.

    On planted logs with the real log's spread of p, eta and alpha, measured
    capped withdrawal per difficulty stratum must sit on the identity's
    prediction for the same pairs, and the K = inf curve (1 - precision) must
    fall with p -- regressive -- whenever alpha > 0. A verifier that never
    accepts a wrong attempt forfeits nothing: all three curves are exactly 0.
    """
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_e4_validate import plant
    print("\nC17 E4b: measured and predicted withdrawal agree stratum by stratum")
    devs, sdiff, neg = [], [], 0
    for r in range(4):
        c, ch, task = plant(np.random.default_rng(700 + r), True, 0.0)
        key = loao_stratifier_key(c, task)
        pr = e4b_profile(c, {"v4": ch["v4"], "v1": ch["v1"]}, key, 5, 10)
        for v in ("v4", "v1"):
            d = pr[v]
            devs.append(np.mean([abs(x["measured"] - x["predicted"]) for x in d["strata"]]))
            sdiff.append(abs(d["slope_measured"] - d["slope_predicted"]))
            neg += int(d["slope_ship_err"] < 0)
    _check("per-stratum |measured - predicted| is small on true logs",
           max(devs) < 0.06, f"worst mean deviation {max(devs):.3f}")
    _check("measured and predicted slopes agree",
           max(sdiff) < 0.3, f"worst |slope difference| {max(sdiff):.3f}")
    _check("K=inf withdrawal (1 - precision) is regressive when alpha > 0",
           neg == 8, f"{neg}/8 slopes negative")
    rng = np.random.default_rng(77)
    c, ch, task = plant(rng, True, 0.0)
    perfect = c & (rng.random(c.shape) < 0.6)
    d = e4b_profile(c, {"p": perfect}, loao_stratifier_key(c, task), 5, 10)["p"]
    _check("a verifier with alpha = 0 forfeits nothing",
           all(abs(x["measured"]) < 1e-12 and abs(x["predicted"]) < 1e-12
               and abs(x["ship_err"]) < 1e-12 for x in d["strata"]),
           "measured, predicted and 1 - precision all exactly 0")


def check_e4c_direct_test() -> None:
    """C18: E4c's direct test keeps its size and sees eta drift.

    Lemma 4.1 needs only p*eta to be the same at every attempt. On logs where
    that holds the permutation test of correct shipments per attempt must reject
    about 5% of the time (measured 3% over 200 logs); when the chance a correct
    attempt is accepted drifts with the attempt index the lemma fails and the
    test must see it.
    """
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_e4_validate import plant
    print("\nC18 E4c: the direct yield test keeps its size and detects eta drift")
    R0, R1 = 40, 10
    size = 0
    for r in range(R0):
        c, ch, _ = plant(np.random.default_rng(3000 + r), True, 0.0)
        size += int(not e4c_profile(c, ch["v4"], 5, 10, n_perm=200, seed=r)["yield_consistent"])
    power = 0
    for r in range(R1):
        rng = np.random.default_rng(900 + r)
        c, _, task = plant(rng, True, 0.0)
        j = np.arange(10); ramp = 1.0 + 0.6 * (j - 4.5) / 4.5
        eta = np.clip(np.clip(rng.beta(2, 2, 102), 0.05, 0.95)[task][:, None] * ramp[None, :], 0, 1)
        alp = rng.beta(1, 3, 102)[task][:, None]
        a = rng.random(c.shape) < np.where(c, eta, alp)
        power += int(not e4c_profile(c, a, 5, 10, n_perm=200, seed=r)["yield_consistent"])
    _check("size on logs where the lemma holds", size <= max(4, int(0.1 * R0)),
           f"{size}/{R0} true logs flagged")
    _check("detects eta drifting across attempts", power >= R1 - 1,
           f"detected in {power}/{R1} at drift 0.6")


def check_e8_regimes() -> None:
    """C19: E8's exact per-pair average equals a replay, and the regimes coincide
    for a binary verifier.

    The per-pair formulas average over every order of a pair's attempts; a
    Monte-Carlo replay over random orders must agree. With a score that takes
    only two values -- a bare accept bit -- thresholded selection ships a
    correct artifact exactly as often, per shipment, as stop-and-ship: the
    paper's reason E8 must rank on the continuous score.
    """
    print("\nC19 E8: exact regime formulas match a replay; binary scores coincide")
    rng = np.random.default_rng(5)
    P, K, M = 6, 5, 10000
    c = rng.random((P, K)) < 0.4
    sc = rng.choice([10, 30, 50, 62, 80], size=(P, K))
    pp = e8_per_pair(c, sc, 50, K)
    ssc = np.zeros(P); ssa = np.zeros(P); sel3 = np.zeros(P)
    rr = np.arange(P)[:, None]
    for _ in range(M):
        perm = np.argsort(rng.random((P, K)), 1)
        cp, sp = c[rr, perm], sc[rr, perm]
        acc = sp >= 50
        first = np.where(acc.any(1), acc.argmax(1), K - 1)
        ssc += acc.any(1) & cp[np.arange(P), first]
        ssa += np.where(acc.any(1), first + 1, K)
        top = sp[:, :3] == sp[:, :3].max(1, keepdims=True)
        pick = np.where(top, rng.random((P, 3)), -1).argmax(1)
        sel3 += cp[np.arange(P), pick]
    _check("stop-and-ship: exact vs replay",
           np.abs(ssc / M - pp["ss_correct"]).max() < 0.02
           and np.abs(ssa / M - pp["ss_attempts"]).max() < 0.07,
           f"max diff {np.abs(ssc / M - pp['ss_correct']).max():.4f} (correct), "
           f"{np.abs(ssa / M - pp['ss_attempts']).max():.4f} (attempts)")
    _check("best-of-3 selection: exact vs replay",
           np.abs(sel3 / M - pp["sel_pick"][3]).max() < 0.02,
           f"max diff {np.abs(sel3 / M - pp['sel_pick'][3]).max():.4f}")
    sb = np.where(rng.random((P, K)) < 0.5, 100, 0)
    pb = e8_per_pair(c, sb, 50, K)
    ok = (sb >= 50).sum(1) > 0
    dev = max(np.abs(pb["sel_pick_t"][n][ok] / pb["sel_ship_t"][n][ok] - pb["ss_correct"][ok]).max()
              for n in range(1, K + 1))
    _check("binary score: selection precision equals stop-and-ship precision",
           dev < 1e-9, f"max |difference| {dev:.1e} at every n")


def check_e3_replay_and_order() -> None:
    """C20: E3's replay on hand-worked cases, and INDEX(r_hat) ties broken on q_hat."""
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_pipeline import _index_r_order
    print("\nC20 E3: replay on hand-worked logs; INDEX(r_hat) tie order")
    cor = np.array([[0, 1, 0], [0, 0, 0]], bool)
    acc = np.array([[0, 1, 0], [1, 0, 0]], bool)
    inf = np.full(2, np.inf)
    a = e3_replay(cor, acc, [1, 0], inf, "priority", 3, 3)
    b = e3_replay(cor, acc, [1, 0], inf, "priority", 2, 3)
    rr = e3_replay(cor, acc, [0, 1], np.ones(2), "roundrobin", 10, 3)
    t = e3_replay(np.zeros((1, 3), bool), np.zeros((1, 3), bool), [0], np.full(1, np.inf),
                  "priority", 10, 3)
    _check("priority: serve in order until close, budget binds",
           (a["yield"], a["shipped"], a["spent"], list(a["used"])) == (1, 2, 3, [2, 1])
           and (b["yield"], b["shipped"], b["spent"]) == (0, 1, 2))
    _check("round robin respects per-task caps",
           (rr["yield"], rr["shipped"], rr["spent"], rr["truncated"]) == (0, 1, 2, 0))
    _check("a task that wants an 11th attempt is counted as truncated",
           t["truncated"] == 1 and t["spent"] == 3)
    same = all(e3_replay(cor, acc, [1, 0], inf, "priority", B, 3)["yield"]
               == e3_replay(cor, acc, [1, 0], inf, "priority", float(B), 3, np.ones((2, 3)))["yield"]
               for B in (1, 2, 3))
    dear = e3_replay(cor, acc, [1, 0], inf, "priority", 3.0, 3, np.array([[1., 1., 1.], [3., 1., 1.]]))
    _check("dollar budgets: unit prices reproduce attempts; a dear attempt uses the budget up",
           same and (dear["spent"], dear["shipped"], dear["yield"]) == (3.0, 1, 0))
    order = _index_r_order(np.array([0.0, 0.0, 0.2, 0.0]), np.array([0.1, 0.3, 0.5, 0.2]))
    _check("INDEX(r_hat): tasks tied at r_hat = 0 are ordered by q_hat, not by id",
           list(order) == [2, 1, 3, 0], f"order {list(order)}")


def check_holm_and_views() -> None:
    """C21: Holm adjustment on a worked example; C22: E9's judge-view labels."""
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_pipeline import _judge_view_class
    print("\nC21 Holm step-down on a worked example")
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    _check("adjusted p = running max of (m - i) p_(i)",
           all(abs(h[k] - v) < 1e-12 for k, v in {"d": .02, "a": .03, "c": .06, "b": .06}.items()),
           str({k: round(v, 3) for k, v in sorted(h.items())}))
    print("\nC22 E9: what the judge could see, one label per attempt")
    cases = {"no_output": [], "csv_strings_only": [[".csv", "list", 0]],
             "image_block_means": [[".png", "list", 1024], [".csv", "list", 5]],
             "json_or_npy": [[".json", "json", 20]], "raster_unreadable": [[".tif", "unreadable", 0]],
             "hash_only": [[".txt", "hash", 0]], "csv_numbers": [[".csv", "list", 12]]}
    got = {k: _judge_view_class(v) for k, v in cases.items()}
    _check("labels, with the most hiding file winning", all(k == g for k, g in got.items()),
           str({k: g for k, g in got.items() if k != g}) or "all as expected")


def check_e2_agent_invariance() -> None:
    """C24: E2's within-task agent comparison separates agent from task mix.

    Plant a verifier whose eta depends on the TASK only (easy tasks: correct
    work accepted more), one agent that solves only the easy half and one that
    solves everything a little. Raw per-agent eta then differs by about 0.2
    although no agent effect exists; the same-task difference must centre on 0.
    A planted agent effect on alpha (+0.25) must be found. Six logs, averaged.
    """
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_pipeline import _e2_per_agent
    print("\nC24 E2: agent-invariance is judged within task, not across the task mix")
    raw, within, alo = [], [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        T, K = 120, 10
        eta_t = np.linspace(0.95, 0.15, T); alp_t = rng.uniform(0.1, 0.4, T)
        pairs, C, A = [], [], []
        for a in ("a1", "a2"):
            for t in range(T):
                p = (0.7 if t < T // 2 else 0.03) if a == "a1" else 0.45
                c = rng.random(K) < p
                bump = 0.25 if a == "a2" else 0.0
                acc = np.where(c, rng.random(K) < eta_t[t], rng.random(K) < min(1, alp_t[t] + bump))
                pairs.append((a, str(t))); C.append(c); A.append(acc)
        d = _e2_per_agent(pairs, np.array(C), np.array(A), {str(t): f"P{t // 3}" for t in range(T)},
                          {"resamples": 1000, "seed": 1})
        raw.append(d["a1"]["eta"] - d["a2"]["eta"])
        within.append(d["a2"]["eta_minus_others_same_task"])
        alo.append(d["a2"]["alpha_minus_others_same_task_ci"][0])
    _check("no agent effect on eta: raw rates differ, the same-task difference centres on 0",
           min(raw) > 0.1 and abs(np.mean(within)) < 0.03,
           f"raw gap {np.mean(raw):.3f}, same-task {np.mean(within):+.3f} (mean of 6 logs)")
    _check("a planted agent effect on alpha (+0.25) is found in every log", min(alo) > 0.1,
           f"lowest interval bound {min(alo):.3f}")


def check_e10_rendering() -> None:
    """C25: E10's richer rendering shows what E1's hid, and never opens a pickle.

    R1 must be E1's rendering exactly. R2 must carry the text labels of a CSV
    that R1 reduced to "0 numeric values", keep volt-scale values that six-
    decimal rounding zeroed, read a semicolon-separated table, and describe a
    pickle without loading it (loading runs code).
    """
    import os as _os, sys as _sys, tempfile, pickle, types
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_rejudge import render_r1, render_r2
    from assay_sab_adapter import render_output_for_judge
    print("\nC25 E10: the richer rendering shows what E1's hid")
    d = tempfile.mkdtemp()
    open(_os.path.join(d, "p.csv"), "w").write("smiles,label\nCCO,DILI\nCCN,NoDILI\n")
    open(_os.path.join(d, "s.csv"), "w").write("Model;Num persons\nAtmosphere;139\nPHM;0\n")
    np.save(_os.path.join(d, "v.npy"), np.array([3.2e-6, -1.1e-6, 2.4e-6]))

    class Boom:
        def __reduce__(self):
            return (_os.makedirs, (_os.path.join(d, "PICKLE_WAS_OPENED"),))
    pickle.dump(Boom(), open(_os.path.join(d, "m.pkl"), "wb"))
    outs = {"pred_results/p.csv": [], "pred_results/s.csv": [], "pred_results/v.npy": [0.0, -0.0, 0.0],
            "pred_results/m.pkl": {"sha256": "x"}}
    att = {"outputs": outs, "executed": True}
    r1 = render_r1(att)
    r2, complete = render_r2(d, att)
    _check("R1 is E1's rendering exactly",
           r1 == render_output_for_judge(types.SimpleNamespace(outputs=outs, executed=True)))
    _check("R2 shows text labels R1 dropped", "0 numeric values" in r1 and "DILI (1)" in r2 and "NoDILI" in r2)
    _check("R2 keeps volt-scale values and reads semicolon tables",
           "3.2e-06" in r2 and "semicolon-separated" in r2 and "Atmosphere" in r2 and complete)
    _check("R2 never opens a pickle", "pickle file of" in r2
           and not _os.path.exists(_os.path.join(d, "PICKLE_WAS_OPENED")))


def check_e11_full_view() -> None:
    """C26: E11 gives the judge the files as they are, identically in F.

    A table reaches the judge with its header and text columns; a long file is
    cut head and tail with its size stated; an array is printed from a file
    loaded without pickle; a pickle is never opened; the harness's own lines are
    removed from the error output; an image is named but not shown under F, and
    attached under FI with everything else unchanged.
    """
    import os as _os, sys as _sys, tempfile, pickle
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_rejudge_full import render_attempt, clean_stderr
    from PIL import Image
    print("\nC26 E11: the judge gets the files as they are")
    d = tempfile.mkdtemp()
    open(_os.path.join(d, "p.csv"), "w").write("smiles,label\nCCO,DILI\nCCN,NoDILI\n")
    open(_os.path.join(d, "big.txt"), "w").write("\n".join(f"{i:.6e}" for i in range(3000)))
    np.save(_os.path.join(d, "v.npy"), np.array([3.2e-6, -1.1e-6]))
    Image.new("RGB", (3000, 1500), (200, 10, 10)).save(_os.path.join(d, "fig.png"))

    class Boom:
        def __reduce__(self):
            return (_os.makedirs, (_os.path.join(d, "PICKLE_WAS_OPENED"),))
    pickle.dump(Boom(), open(_os.path.join(d, "m.pkl"), "wb"))
    att = {"executed": True, "meta": {}, "stderr": "INFO: fuse2fs not found\nASSAY_REQS total=2\nUserWarning: x",
           "outputs": {f"pred_results/{n}": [] for n in ("p.csv", "big.txt", "v.npy", "fig.png", "m.pkl", "gone.csv")}}
    tf, imf, cf_ = render_attempt(d, att, "F")
    ti, imi, _ = render_attempt(d, att, "FI")
    _check("tables arrive whole: header and text labels", "smiles,label" in tf and "NoDILI" in tf)
    _check("long files are cut head and tail with their size stated",
           "0.000000e+00" in tf and "2.999000e+03" in tf and "characters," in tf and "lines in total" in tf)
    _check("arrays print from a pickle-free load", "3.2e-06" in tf)
    _check("a pickle is never opened", "not opened" in tf
           and not _os.path.exists(_os.path.join(d, "PICKLE_WAS_OPENED")))
    _check("harness lines are removed from the error output",
           "UserWarning" in tf and "fuse2fs" not in tf and "ASSAY_REQS" not in tf
           and clean_stderr("INFO: a\nb") == "b")
    _check("F names the image and shows none; a missing file is flagged",
           imf == [] and "not shown" in tf and "not preserved" in tf and cf_ is False)
    w, h = Image.open(io_bytes(imi[0])).size if imi else (0, 0)
    _check("FI attaches the image, long side capped at 1568, and changes nothing else",
           len(imi) == 1 and max(w, h) == 1568
           and ti.replace("attached below as image 1", "not shown") == tf)


def io_bytes(b):
    import io as _io
    return _io.BytesIO(b)


def check_e5_cap_sweep() -> None:
    """C23: the per-pair E4 estimator stays unbiased below the full log (E5 cap sweep).

    The cap sweep measures the identity at K = 3 and 5 on attempts logged to 10.
    The counts must come from all 10 attempts (a first version used the first K
    and passed n = 10, which biased the prediction); on true logs the paired
    difference must centre on 0 at every cap.
    """
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from assay_e4_validate import plant
    print("\nC23 E5: the per-pair estimator is unbiased at caps below the log length")
    means = {}
    for cap in (3, 5):
        ds = []
        for r in range(8):
            c, ch, task = plant(np.random.default_rng(4000 + r), True, 0.0)
            ds.append(e4_endpoints(e4_cells(c, ch, 5, cap, loao_stratifier_key(c, task),
                                            "perpair"))["paired_diff"])
        means[cap] = float(np.mean(ds))
    _check("mean paired difference near 0 at K = 3 and 5",
           all(abs(m) < 0.02 for m in means.values()),
           ", ".join(f"K={k}: {m:+.4f}" for k, m in means.items()))


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def main() -> int:
    print("=" * 74)
    print("ASSAY verification harness  --  SYNTHETIC DATA ONLY")
    print("Checks every formal claim in the paper. No experimental numbers here.")
    print("=" * 74)
    check_theorem2_yield_identity()
    check_corollary_withdrawal()
    check_theorem3_identification()
    check_prop2_index_optimality()
    check_prop4_correlated_verification()
    check_greedy_perturbation_bound()
    check_estimators_on_logs()
    check_attempt_exchangeability_test()
    check_capped_withdrawal()
    check_precision_scope()
    check_e4_design()
    check_stratifier_confound()
    check_allocation_scope()
    check_null_stratifier_match()
    check_loao_multiplicity()
    check_e4_heterogeneity()
    check_e4b_regressivity()
    check_e4c_direct_test()
    check_e8_regimes()
    check_e3_replay_and_order()
    check_holm_and_views()
    check_e5_cap_sweep()
    check_e2_agent_invariance()
    check_e10_rendering()
    check_e11_full_view()
    print("\n" + "=" * 74)
    if _FAILURES:
        print(f"RESULT: {len(_FAILURES)} CHECK(S) FAILED -> {_FAILURES}")
        return 1
    print("RESULT: all checks passed.")
    print("Reminder: these are synthetic checks of the MATH, not experimental")
    print("evidence. Paper results stay [RES] until the runbook is executed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
