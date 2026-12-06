"""
assay_e4_audit.py -- the E4 forfeiture test, planned and revised, plus the
planted-log calibration reported in Appendix A.5.

Usage
  python3 assay_e4_audit.py --selftest            # fast planted-log smoke test
  python3 assay_e4_audit.py --calibrate           # full Appendix A.5 table (~3 min)
  python3 assay_e4_audit.py --extras              # Appendix A.5 side claims (~20 s)
  python3 assay_e4_audit.py --log attempts.jsonl  # run both tests on real E1 logs

Real-log schema (one JSON object per attempt, as in assay_runbook.txt):
  {"agent": "a2", "task": "bio_014", "attempt": 3, "correct": false,
   "verifiers": {"v1_executes": true, "v2_schema": true, ...}}

What the revised test checks: measured forfeiture (replay of stop-on-accept on
each pair's logged order) minus predicted forfeiture, read against a null that
permutes attempt order within pairs. The prediction for a pair with m accepting
attempts among its N logged attempts is the expected capped first-accept time
over random orders of those attempts, sum_{i<K} C(N-m,i)/C(N,i): the
finite-sample form of Eq. (1), unbiased under exchangeability. Plugging the
pair's frequencies into Eq. (1) instead ("plugin") is biased at N = 10 because
Eq. (1) is convex in the rates (about -0.02 in the paired difference on
planted logs); it is kept as an option for comparison. Because only the order changes under the
null, the test checks exchangeability of attempt order, which is what Eq. (1)
needs beyond algebra. It is blind to violations that leave order exchangeable.

This file re-implements both tests FROM THEIR DESCRIPTION. It is an audit aid,
not the authors' production code; run the authors' implementation through
`calibrate()` before relying on either. It never fabricates a result: every
number it prints is computed from the logs it is given or from planted logs
that it labels SYNTHETIC. NumPy only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np


# ---------------------------------------------------------------- basics --
def E(x, K):
    """Expected attempts of a geometric with rate x capped at K."""
    x = np.asarray(x, float)
    out = np.full_like(x, float(K))
    nz = x > 1e-12
    out[nz] = (1 - (1 - x[nz]) ** K) / x[nz]
    return out


def used(acc, K):
    """Attempts consumed by stop-on-accept over each row, capped at K."""
    a = acc[:, :K]
    first = np.argmax(a, axis=1) + 1
    return np.where(a.any(axis=1), first, K)


def E_wor_table(N, K):
    """Expected attempts consumed when a pair's N logged outcomes, m of them
    accepting, are read in random order and capped at K <= N (index m)."""
    from math import comb
    return np.array([sum(comb(N - m, i) / comb(N, i) for i in range(K))
                     for m in range(N + 1)])


def loao_key(correct, agent, task):
    """Leave-one-agent-out difficulty: other agents' mean success on the task."""
    ph = correct.mean(1)
    key = np.empty_like(ph)
    for i in range(len(ph)):
        others = (task == task[i]) & (agent != agent[i])
        key[i] = ph[others].mean() if others.any() else ph[i]
    return key


def strata_of(key, S):
    return np.array_split(np.argsort(key, kind="stable"), S)


# ------------------------------------------------ revised (per-pair) test --
def revised_endpoint(correct, acc, key, K, S=5, predictor="exact"):
    diffs = []
    N = correct.shape[1]
    tab = E_wor_table(N, K) if predictor == "exact" else None
    for a in acc.values():
        ref = a & correct
        u_real, u_ref = used(a, K), used(ref, K)
        if predictor == "exact":
            Eq, Er = tab[a.sum(1)], tab[ref.sum(1)]
        else:
            Eq, Er = E(a[:, :K].mean(1), K), E(ref[:, :K].mean(1), K)
        for st in strata_of(key, S):
            meas = 1 - u_real[st].mean() / u_ref[st].mean()
            pred = 1 - Eq[st].mean() / Er[st].mean()
            diffs.append(meas - pred)
    return float(np.mean(diffs))


def revised_null(rng, correct, acc, key, K, S=5, n_perm=300, predictor="exact"):
    out = []
    for _ in range(n_perm):
        idx = np.argsort(rng.random(correct.shape), axis=1)
        c = np.take_along_axis(correct, idx, 1)
        ac = {n: np.take_along_axis(a, idx, 1) for n, a in acc.items()}
        out.append(revised_endpoint(c, ac, key, K, S, predictor))
    return np.quantile(out, [0.025, 0.975])


# ------------------------------------- planned (pooled-rate) test, for audit --
def planned_endpoint(correct, acc, key, K, S=5):
    diffs = []
    for a in acc.values():
        for st in strata_of(key, S):
            h1, h2 = st[0::2], st[1::2]
            real = used(a[h1], K).mean()
            ref = used(a[h1] & correct[h1], K).mean()
            c2, a2 = correct[h2], a[h2]
            if not c2.any() or not (~c2).any():
                continue
            pp, ee, aa = c2.mean(), a2[c2].mean(), a2[~c2].mean()
            r = pp * ee
            q = r + (1 - pp) * aa
            wpred = 1 - E(np.array([q]), K)[0] / E(np.array([r]), K)[0]
            diffs.append((1 - real / ref) - wpred)
    return float(np.mean(diffs))


def planned_null(rng, correct, acc, key, K, S=5, n_sim=300):
    """Homogeneous-rate parametric null, as in the planned design."""
    ph = correct.mean(1)
    rates = {n: (a[correct].mean(), a[~correct].mean()) for n, a in acc.items()}
    out = []
    for _ in range(n_sim):
        c = rng.random(correct.shape) < ph[:, None]
        ac = {n: np.where(c, rng.random(c.shape) < e, rng.random(c.shape) < al)
              for n, (e, al) in rates.items()}
        out.append(planned_endpoint(c, ac, key, K, S))
    return np.quantile(out, [0.025, 0.975])


# ------------------------------------------------------- planted logs -----
def planted_logs(rng, het, A=4, T=102, N=10, drift=0.0):
    """SYNTHETIC logs with i.i.d. attempts per pair (identity true) unless
    drift > 0, which makes the false-accept rate rise across attempt index."""
    sig = lambda x: 1 / (1 + np.exp(-x))
    lg = lambda p: np.log(p / (1 - p))
    d = rng.normal(-0.4, 1.6, T)
    b = np.linspace(-0.3, 0.5, A)
    p = sig(d[None, :] + b[:, None]).ravel()
    P = p.size
    j = np.arange(N)[None, :]
    ramp = 1 + drift * (j - (N - 1) / 2) / (N - 1)
    correct = rng.random((P, N)) < p[:, None]
    acc = {}
    a_exec = sig(lg(0.72) + het * 1.5 * rng.normal(0, 1, P))
    for name, a0 in (("v1", a_exec), ("v2", np.clip(a_exec - 0.01, 0.001, 0.999))):
        al = np.clip(a0[:, None] * ramp, 0, 1)
        acc[name] = np.where(correct, True, rng.random((P, N)) < al)
    for name, e0, a0 in (("v4", 0.83, 0.47), ("v5", 0.83, 0.43)):
        eta = sig(lg(e0) + het * rng.normal(0, 1, P))
        al = np.clip(sig(lg(a0) + het * rng.normal(0, 1, P))[:, None] * ramp, 0, 1)
        acc[name] = np.where(correct, rng.random((P, N)) < eta[:, None],
                             rng.random((P, N)) < al)
    acc["v6"] = acc["v2"] | acc["v5"]
    agent = np.repeat(np.arange(A), T)
    task = np.tile(np.arange(T), A)
    return correct, acc, agent, task


def calibrate(n_data=60, n_null=150, seed=11, hets=(0.0, 0.5, 1.0, 1.5),
              drifts=(0.5, 1.0), K=10):
    rng = np.random.default_rng(seed)
    print("SYNTHETIC calibration: planted logs, identity true unless drift > 0")
    print(f"{n_data} datasets per row, {n_null} null draws each, K={K}\n")
    print(f"{'heterogeneity':>13} | planned reject | revised reject")
    rows = []
    for h in hets:
        rp = rr = 0
        for _ in range(n_data):
            c, acc, ag, tk = planted_logs(rng, h)
            key = loao_key(c, ag, tk)
            lo, hi = planned_null(rng, c, acc, key, K, n_sim=n_null)
            rp += not lo <= planned_endpoint(c, acc, key, K) <= hi
            lo, hi = revised_null(rng, c, acc, key, K, n_perm=n_null)
            rr += not lo <= revised_endpoint(c, acc, key, K) <= hi
        rows.append((h, rp / n_data, rr / n_data))
        print(f"{h:>13.1f} | {rp/n_data:>14.2f} | {rr/n_data:>14.2f}   (counts {rp}/{n_data}, {rr}/{n_data})")
    print("\nrevised test, power against false-accept drift across attempts:")
    power = []
    for dr in drifts:
        rr = 0
        for _ in range(n_data):
            c, acc, ag, tk = planted_logs(rng, 1.0, drift=dr)
            key = loao_key(c, ag, tk)
            lo, hi = revised_null(rng, c, acc, key, K, n_perm=n_null)
            rr += not lo <= revised_endpoint(c, acc, key, K) <= hi
        power.append((dr, rr / n_data))
        print(f"  drift {dr:.1f}: reject {rr/n_data:.2f}   (count {rr}/{n_data})")
    return rows, power


# -------------------------------------------------------------- real logs --
def load_log(path, drop=("v3",)):
    recs = defaultdict(dict)
    names = None
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ver = r["verifiers"]
            keep = {k: v for k, v in ver.items() if not any(k.startswith(d) for d in drop)}
            if names is None:
                names = sorted(keep)
            if any(keep[k] is None for k in names):
                raise ValueError(f"undefined verifier bit in {r['agent']},{r['task']}; not imputing")
            recs[(r["agent"], r["task"])][int(r["attempt"])] = (bool(r["correct"]), keep)
    pairs = sorted(recs)
    N = min(len(v) for v in recs.values())
    correct = np.array([[recs[p][j][0] for j in sorted(recs[p])[:N]] for p in pairs])
    acc = {n: np.array([[recs[p][j][1][n] for j in sorted(recs[p])[:N]] for p in pairs])
           for n in names}
    agents = sorted({p[0] for p in pairs}); tasks = sorted({p[1] for p in pairs})
    agent = np.array([agents.index(p[0]) for p in pairs])
    task = np.array([tasks.index(p[1]) for p in pairs])
    return correct.astype(bool), {n: a.astype(bool) for n, a in acc.items()}, agent, task


def run_on_log(path, K=10, seed=0, n=300):
    c, acc, ag, tk = load_log(path)
    key = loao_key(c, ag, tk)
    rng = np.random.default_rng(seed)
    x = revised_endpoint(c, acc, key, K)
    lo, hi = revised_null(rng, c, acc, key, K, n_perm=n)
    xp = revised_endpoint(c, acc, key, K, predictor="plugin")
    y = planned_endpoint(c, acc, key, K)
    plo, phi = planned_null(rng, c, acc, key, K, n_sim=n)
    print(f"pairs {c.shape[0]}, attempts/pair {c.shape[1]}, checks {sorted(acc)}")
    print(f"revised (exact predictor): {x:+.4f}  null [{lo:+.4f}, {hi:+.4f}]  -> {'inside' if lo<=x<=hi else 'OUTSIDE'}")
    print(f"same statistic with the plug-in predictor (biased at small N): {xp:+.4f}")
    print(f"planned: {y:+.4f}  null [{plo:+.4f}, {phi:+.4f}]  -> {'inside' if plo<=y<=phi else 'OUTSIDE'}")
    print("Note: the planned test is miscalibrated under heterogeneity (see --calibrate).")


# ------------------------------------------- Appendix A.5, the two side claims --
def _alpha_strata(correct, a, K, S=5):
    """Strata of a pair's own false-accept rate: accepts among its wrong attempts."""
    wrong = (~correct[:, :K]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ah = np.where(wrong > 0, (a & ~correct)[:, :K].sum(1) / wrong, np.nan)
    ok = np.where(np.isfinite(ah))[0]
    return np.array_split(ok[np.argsort(ah[ok], kind="stable")], S)


def _yield_ratio(correct, a, strata, K):
    """Per stratum: correct shipments per attempt consumed, over p*eta."""
    hit = a[:, :K].any(1)
    first = np.argmax(a[:, :K], axis=1)
    y = hit & correct[np.arange(len(correct)), first]
    n = used(a, K)
    out = []
    for st in strata:
        r_bar = (a & correct)[st, :K].mean()
        out.append((y[st].sum() / n[st].sum()) / r_bar if r_bar > 0 else np.nan)
    return np.array(out)


def extras(n_data=300, n_yield=600, n_perm=40, seed=12,
           hets=(0.0, 0.5, 1.0, 1.5), K=10, het_yield=1.0):
    """The two side claims of Appendix A.5 on planted logs where the identity
    holds: (1) plugging a pair's frequency m/N into Eq. (1) shifts the paired
    difference, the exact form does not; (2) the pooled yield ratio climbs
    across strata of alpha-hat, and order-free replays climb alike."""
    rng = np.random.default_rng(seed)
    print("SYNTHETIC extras for Appendix A.5: planted logs, identity true")
    print(f"K={K}\n")
    print(f"(1) mean paired difference, measured minus predicted, {n_data} datasets per row")
    print(f"{'heterogeneity':>13} | exact form | plug-in m/N")
    ex_all, pl_all = [], []
    for h in hets:
        ex, pl = [], []
        for _ in range(n_data):
            c, acc, ag, tk = planted_logs(rng, h)
            key = loao_key(c, ag, tk)
            ex.append(revised_endpoint(c, acc, key, K, predictor="exact"))
            pl.append(revised_endpoint(c, acc, key, K, predictor="plugin"))
        ex_all += ex; pl_all += pl
        print(f"{h:>13.1f} | {np.mean(ex):>+10.4f} | {np.mean(pl):>+11.4f}")
    print(f"{'all rows':>13} | {np.mean(ex_all):>+10.4f} | {np.mean(pl_all):>+11.4f}"
          f"   ({len(ex_all)} datasets)")
    print(f"\n(2) yield ratio by stratum of alpha-hat, same-family-judge rates,"
          f" heterogeneity {het_yield}, {n_yield} datasets")
    logged, free = [], []
    for _ in range(n_yield):
        c, acc, ag, tk = planted_logs(rng, het_yield)
        a = acc["v4"]
        strata = _alpha_strata(c, a, K)
        logged.append(_yield_ratio(c, a, strata, K))
        draws = []
        for _ in range(n_perm):
            idx = np.argsort(rng.random(c.shape), axis=1)
            draws.append(_yield_ratio(np.take_along_axis(c, idx, 1),
                                      np.take_along_axis(a, idx, 1), strata, K))
        free.append(np.nanmean(draws, axis=0))
    logged, free = np.nanmean(logged, axis=0), np.nanmean(free, axis=0)
    fmt = lambda v, d: " ".join(f"{x:.{d}f}" for x in v)
    print(f"  logged order : {fmt(logged, 2)}")
    print(f"  order-free   : {fmt(free, 2)}   ({n_perm} random orders per dataset)")
    print(f"  logged / free: {fmt(logged / free, 3)}")
    return np.mean(ex_all), np.mean(pl_all), logged, free


def selftest():
    """Small planted-log smoke test. Checks computations, asserts no outcome
    beyond what it computes: the revised null must contain the revised
    endpoint in most i.i.d. datasets, and a strong drift must be detected."""
    rows, power = calibrate(n_data=8, n_null=40, hets=(1.0,), drifts=(1.0,))
    ok = rows[0][2] <= 0.25 and power[0][1] >= 0.75
    print("\nSELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--log")
    a = ap.parse_args()
    if a.log:
        run_on_log(a.log)
    elif a.calibrate:
        calibrate()
    elif a.extras:
        extras()
    else:
        sys.exit(selftest())
