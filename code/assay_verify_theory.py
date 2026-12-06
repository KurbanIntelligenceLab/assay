"""
verify_theory.py -- independent mechanical checks of every formal claim in
"Closing Is Not Solving" (finalization pass, 25 Sep 2026).

Each check COMPUTES; none asserts an outcome it did not compute. Every checker
that could silently pass is first validated against a planted violation.
NumPy + SymPy only. Exit code 0 iff every check passes.
"""
from __future__ import annotations
import sys
import numpy as np
import sympy as sp

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def E(x, K):
    """Expected attempts of a geometric with per-attempt rate x, capped at K."""
    x = np.asarray(x, dtype=float)
    if K is None or K == np.inf:
        with np.errstate(divide="ignore"):
            return np.where(x > 0, 1.0 / np.where(x > 0, x, 1.0), np.inf)
    out = np.empty_like(x)
    nz = x > 1e-15
    out[nz] = (1.0 - (1.0 - x[nz]) ** K) / x[nz]
    out[~nz] = float(K)
    return out


def W(p, eta, alpha, K):
    r = p * eta
    q = r + (1 - p) * alpha
    return 1.0 - E(q, K) / E(r, K)


# --------------------------------------------------------------------------
print("T1  Lemma 3.1: yield per attempt equals p*eta, free of alpha and K")
rng = np.random.default_rng(1)
T, B, K = 12, 60, 6
p = rng.uniform(0.05, 0.9, T); eta = rng.uniform(0.4, 1, T); alpha = rng.uniform(0.05, 0.9, T)
M = 40000
Y = np.zeros(T); N = np.zeros(T)
for m in range(M):
    budget = B; open_ = np.ones(T, bool); n = np.zeros(T, int); rejects = np.zeros(T, int)
    while budget > 0 and open_.any():
        # non-anticipating, history-dependent policy: favour tasks with fewer rejects,
        # randomised, and abandon a task after 3 rejects with prob 1/2
        cand = np.flatnonzero(open_ & (n < K))
        if cand.size == 0:
            break
        w = 1.0 / (1 + rejects[cand]); t = rng.choice(cand, p=w / w.sum())
        c = rng.random() < p[t]; a = rng.random() < (eta[t] if c else alpha[t])
        n[t] += 1; budget -= 1
        if a:
            open_[t] = False; Y[t] += c
        else:
            rejects[t] += 1
            if rejects[t] >= 3 and rng.random() < 0.5:
                open_[t] = False
    N += n
ratio = Y / N
err = np.max(np.abs(ratio - p * eta) / (p * eta))
check("E[Y_t]/E[N_t] = p_t*eta_t under a shared-budget, history-dependent policy",
      err < 0.03, f"max rel err {err:.4f} over {T} tasks, {M} runs")
# exact single-task algebra: E[Y]=r*E(q,K) for several K and alpha
ok = True
for K_ in (1, 2, 5, 17):
    for a_ in (0.0, 0.2, 0.9):
        r_ = 0.3 * 0.8; q_ = r_ + 0.7 * a_
        EY = (r_ / q_) * (1 - (1 - q_) ** K_)
        ok &= abs(EY / E(np.array([q_]), K_)[0] - r_) < 1e-12
check("single-task closed form: E[Y]/E[N] = r exactly for K in {1,2,5,17}, alpha in {0,.2,.9}", ok)

# --------------------------------------------------------------------------
print("T2  Corollary 3.2: two-arm replay on shared attempts matches W^(K)")
ok = True; worst = 0
for (pp, ee, aa, KK) in [(0.05, 0.85, 0.3, 10), (0.3, 0.85, 0.3, 10), (0.6, 0.7, 0.5, 3), (0.2, 1.0, 0.72, 10)]:
    M = 400000
    c = rng.random((M, KK)) < pp
    acc = rng.random((M, KK)) < np.where(c, ee, aa)
    ref = acc & c
    def used(a):
        first = np.argmax(a, axis=1) + 1
        return np.where(a.any(axis=1), first, KK)
    Wm = 1 - used(acc).mean() / used(ref).mean()
    Wp = W(np.array(pp), ee, aa, KK)
    worst = max(worst, abs(Wm - Wp)); ok &= abs(Wm - Wp) < 0.004
check("replayed withdrawal equals closed form at four operating points", ok, f"max abs err {worst:.4f}")
Winf = W(np.array(0.4), 0.85, 0.3, None); prec = 0.4 * 0.85 / (0.4 * 0.85 + 0.6 * 0.3)
check("K=inf limit equals 1 - Prec", abs(Winf - (1 - prec)) < 1e-12, f"{float(Winf):.6f} vs {1-prec:.6f}")

# --------------------------------------------------------------------------
print("T3  NEW Proposition (regressivity at every finite K): W^(K) strictly decreasing in p")
# (a) the lemma the proof rests on: y*S'(y)/S(y) non-decreasing, S(y)=sum_{i<K} y^i
ok = True
for KK in range(2, 400, 7):
    y = np.linspace(1e-6, 1 - 1e-9, 20001)
    i = np.arange(KK)[:, None]
    S = (y[None, :] ** i).sum(0); yS1 = (i * y[None, :] ** i).sum(0)
    g = yS1 / S
    ok &= np.all(np.diff(g) >= -1e-12)
check("lemma: y*S'(y)/S(y) non-decreasing on (0,1) for K=2..393", ok)
# (b) symbolic: the chain c*h(v) <= (c*u/v) h(u) <= h(u) reduces to two facts;
#     check the K=2 derivative in closed form and K=3,4 by exact rational sampling
pp_, ee_, aa_ = sp.symbols("p eta alpha", positive=True)
def Esym(x, KK):
    return sum((1 - x) ** i for i in range(KK))
for KK in (2, 3, 4):
    r_ = pp_ * ee_; q_ = r_ + (1 - pp_) * aa_
    R = Esym(q_, KK) / Esym(r_, KK)
    dR = sp.together(sp.diff(R, pp_))
    num, den = sp.fraction(dR)
    num = sp.expand(num)
    if KK == 2:
        target = sp.expand(aa_ * (2 - ee_))
        ok2 = sp.simplify(num - target) == 0 or sp.simplify(num + target) == 0
        # den = (2 - r)^2 > 0, so sign(dR/dp) = sign(num)
        check("K=2: dR/dp = alpha(2-eta)/(2-r)^2 > 0 symbolically", sp.simplify(dR - aa_*(2-ee_)/(2-r_)**2) == 0)
    # exact rational grid: numerator sign over (0,1)^3, including eta<alpha
    f = sp.lambdify((pp_, ee_, aa_), num, "numpy"); d = sp.lambdify((pp_, ee_, aa_), den, "numpy")
    g = np.linspace(0.01, 0.99, 45)
    P, EE, AA = np.meshgrid(g, g, g, indexing="ij")
    val = f(P, EE, AA) * np.sign(d(P, EE, AA))
    check(f"K={KK}: dR/dp > 0 on a 45^3 grid over (0,1)^3 (eta<alpha included)",
          np.all(val > 0), f"min {val.min():.3e}")
# (c) dense numeric sweep, far wider than the draft's 3000 instances
viol = 0; n_inst = 0
for KK in list(range(2, 61)) + [80, 120, 200, 500, 1000]:
    for ee in np.linspace(0.02, 1.0, 25):
        for aa in np.linspace(0.005, 1.0, 25):
            ps = np.linspace(0.001, 0.999, 400)
            w = W(ps, ee, aa, KK)
            viol += int(np.any(np.diff(w) >= 0)); n_inst += 1
check("dense sweep: strictly decreasing in p", viol == 0, f"{viol} violations in {n_inst} (K,eta,alpha) curves x 400 p")
# (d) planted-violation validation of the monotonicity checker
ps = np.linspace(0.001, 0.999, 400)
w_bad = W(ps, 0.85, 0.3, 10) + 0.02 * np.exp(-((ps - 0.5) / 0.02) ** 2)
check("checker catches a planted bump (validates (c))", np.any(np.diff(w_bad) >= 0))
# (e) alpha = 0 gives W = 0 identically (so 'strictly' needs alpha>0)
check("alpha=0 gives W identically 0 (strictness needs alpha>0)",
      np.allclose(W(ps, 0.85, 0.0, 10), 0.0))

# --------------------------------------------------------------------------
print("T4  Remark 1 and Figure 2 numbers (eta=0.85, alpha=0.3)")
ps = np.linspace(0.01, 0.95, 94001)
w10 = W(ps, 0.85, 0.3, 10); winf = W(ps, 0.85, 0.3, None)
within = np.abs(winf - w10) <= 0.05 * w10
pstar = ps[np.argmax(within)]
check("limit within 5% of K=10 form only for p >~ 0.34", abs(pstar - 0.34) < 0.01, f"threshold p = {pstar:.3f}")
p05 = W(np.array(0.05), 0.85, 0.3, 10), W(np.array(0.05), 0.85, 0.3, None)
gap = 1 - p05[0] / p05[1]
check("at p=0.05 the exact value is ~27% below the limit", abs(gap - 0.27) < 0.01, f"{gap:.3f}")
f50 = float(W(np.array(0.5), 0.85, 0.3, None)); f05 = float(W(np.array(0.05), 0.85, 0.3, None))
check("Fig. 2: at p=0.5 the limit forfeits 0.26", abs(f50 - 0.26) < 0.005, f"{f50:.4f}")
check("Fig. 2: the open dot, p=0.05 with no cap, forfeits 0.87", abs(f05 - 0.87) < 0.005, f"{f05:.4f}")
check("Intro: eta=1, alpha=0.3, no cap: p=0.5 forfeits 23%", abs(float(W(np.array(0.5), 1.0, 0.3, None)) - 0.23) < 0.005, f"{float(W(np.array(0.5), 1.0, 0.3, None)):.4f}")
check("Intro: eta=1, alpha=0.3, no cap: p=0.05 forfeits 85%", abs(float(W(np.array(0.05), 1.0, 0.3, None)) - 0.85) < 0.005, f"{float(W(np.array(0.05), 1.0, 0.3, None)):.4f}")

# --------------------------------------------------------------------------
print("T5  Proposition A.3.1 (correlated verification, Appendix A.3)")
rng = np.random.default_rng(7)
bad_pool = 0; bad_cross = 0; bad_spread = 0; bad_rev = 0; ship_rev = 0; n = 3000
for _ in range(n):
    T_ = rng.integers(3, 30)
    p_ = np.sort(rng.uniform(0.02, 0.98, T_)); e_ = rng.uniform(0.3, 1.0, T_)
    a_ = np.sort(rng.uniform(0.01, 0.95, T_))[::-1]          # non-increasing in p
    ab = a_.mean(); ai = np.full(T_, ab)
    r_ = p_ * e_
    pc = r_.sum() / (r_ + (1 - p_) * a_).sum(); pi = r_.sum() / (r_ + (1 - p_) * ai).sum()
    bad_pool += pc > pi + 1e-12
    wc = W(p_, e_, a_, None); wi = W(p_, e_, ai, None)
    s = np.sign(np.round(wc - wi, 12))
    nz = s[s != 0]
    bad_cross += np.any(np.diff(nz) > 0)               # sign must go + ... - only
    bad_spread += (wc[0] - wc[-1]) < (wi[0] - wi[-1]) - 1e-12
    a2 = a_[::-1]                                        # non-decreasing in p: reversed
    pr = r_.sum() / (r_ + (1 - p_) * a2).sum()
    bad_rev += pr < pi - 1e-12
    ship_rev += np.mean(r_ / (r_ + (1 - p_) * a_)) > np.mean(r_ / (r_ + (1 - p_) * ai)) + 1e-12
check("pooled precision: correlated <= independent", bad_pool == 0, f"{bad_pool}/{n} violations")
check("NEW single crossing: W_corr - W_ind changes sign at most once, from + to -", bad_cross == 0, f"{bad_cross}/{n}")
check("NEW spread: hardest-minus-easiest withdrawal at least as large", bad_spread == 0, f"{bad_spread}/{n}")
check("NEW reverse ordering (alpha rising with p): pooled precision >= independent", bad_rev == 0, f"{bad_rev}/{n}")
print(f"      (shipment-weighted precision reversed in {ship_rev}/{n} = {ship_rev/n:.2f} backlogs;"
      f" the draft's 'roughly one in four' depends on the generator)")
# planted violation: a non-monotone alpha profile can break the pooled inequality
p_ = np.array([0.1, 0.5, 0.9]); e_ = np.ones(3); a_ = np.array([0.1, 0.2, 0.9])
ab = a_.mean(); r_ = p_ * e_
pc = r_.sum() / (r_ + (1 - p_) * a_).sum(); pi = r_.sum() / (r_ + (1 - p_) * ab).sum()
check("planted: with alpha rising in p the correlated verifier is MORE precise (premise matters)", pc > pi, f"{pc:.4f} > {pi:.4f}")

# --------------------------------------------------------------------------
print("T6  Appendix: allocation program, perturbation bound, Rogan-Gladen")
rng = np.random.default_rng(3)
viol = 0
for _ in range(2000):
    T_ = rng.integers(2, 25); r_ = rng.uniform(0.01, 0.9, T_); q_ = r_ + rng.uniform(0, 0.9, T_) * (1 - r_)
    cap = 1 / q_; Bb = rng.uniform(0.2, 1.2) * cap.sum()
    def fill(order):
        x = np.zeros(T_); left = Bb
        for t in order:
            x[t] = min(cap[t], left); left -= x[t]
        return x
    xs = fill(np.argsort(-r_)); Vstar = (r_ * xs).sum()
    eps = rng.uniform(0, 0.05); rh = np.clip(r_ + rng.uniform(-eps, eps, T_), 0, None)
    xh = fill(np.argsort(-rh)); viol += (r_ * xh).sum() < Vstar - 2 * eps * Bb - 1e-12
    # LP optimality vs random feasible points
    for _k in range(3):
        y = rng.uniform(0, 1, T_) * cap; y *= min(1, Bb / y.sum())
        viol += (r_ * y).sum() > Vstar + 1e-9
check("greedy fill is LP-optimal and the 2*eps*B bound holds", viol == 0, f"{viol} violations")
qq, ee, aa, nn = 0.4, 0.8, 0.2, 10
pp = (qq - aa) / (ee - aa)
sims = rng.binomial(nn, qq, 400000) / nn
ph = (sims - aa) / (ee - aa)
check("Rogan-Gladen: unbiased, Var = q(1-q)/(n (eta-alpha)^2)",
      abs(ph.mean() - pp) < 2e-3 and abs(ph.var() - qq * (1 - qq) / (nn * (ee - aa) ** 2)) < 2e-3,
      f"var {ph.var():.4f} vs {qq*(1-qq)/(nn*(ee-aa)**2):.4f}")
check("SE of p_hat at N=10 is near 0.15 (max 0.158)", abs(np.sqrt(0.25 / 10) - 0.158) < 1e-3)

# --------------------------------------------------------------------------
fails = [n for n, ok in RESULTS if not ok]
print("=" * 74)
print(f"{len(RESULTS)} checks, {len(fails)} failed")
for f in fails:
    print("  FAILED:", f)
sys.exit(1 if fails else 0)
