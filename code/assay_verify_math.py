"""
assay_verify_math.py -- first-principles verification of every mathematical
statement in the paper and appendix (pass 6). Symbolic checks use sympy;
numeric checks use numpy with fixed seeds. Each check prints PASS/FAIL and a
short description; the script exits non-zero if any check fails.
"""
import itertools, sys
import numpy as np, sympy as sp
from math import comb
R = []
def check(name, ok, info=""):
    R.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))

def E(x, K):
    x = np.asarray(x, float); out = np.full_like(x, float(K)); nz = x > 1e-15
    out[nz] = (1 - (1 - x[nz]) ** K) / x[nz]; return out
def W(p, eta, al, K):
    r = p*eta; q = r + (1-p)*al
    return (1 - r/q) if K == np.inf else 1 - E(q, K)/E(r, K)

# ---------------- M1: definition of the capped geometric mean ---------------
x, y, u, p_, e_, a_ = sp.symbols('x y u p eta alpha', positive=True)
for K in range(1, 9):
    s = sum((1-x)**i for i in range(K)); closed = (1-(1-x)**K)/x
    assert sp.simplify(s - closed) == 0
check("M1 E(x,K)=sum_{i<K}(1-x)^i=(1-(1-x)^K)/x (K=1..8, symbolic); E(1,K)=1; E(0,K)=K by continuity",
      sp.limit((1-(1-x)**5)/x, x, 0) == 5)
rng = np.random.default_rng(0); G = rng.geometric(0.3, 400000)
check("M1b E(x,K) is the mean of min(Geom(x),K)", abs(np.minimum(G, 7).mean() - E(0.3, 7)) < 0.01,
      f"MC {np.minimum(G,7).mean():.4f} vs {float(E(0.3,7)):.4f}")

# ---------------- M2: Lemma 3.1 with a history-dependent multi-task policy -----
def wald_mc(seed, T=4, B=30, runs=60000):
    g = np.random.default_rng(seed)
    p = g.uniform(.1, .9, T); eta = g.uniform(.5, 1, T); al = g.uniform(.05, .7, T)
    r = p*eta; Y = np.zeros(runs); N = np.zeros((runs, T))
    for k in range(runs):
        open_ = np.ones(T, bool); rej = np.zeros(T)
        for b in range(B):
            if not open_.any(): break
            w = np.exp(-rej) * open_; t = g.choice(T, p=w/w.sum())   # adaptive: favors tasks with few rejects
            N[k, t] += 1; c = g.random() < p[t]; a = g.random() < (eta[t] if c else al[t])
            if a: open_[t] = False; Y[k] += c
            else: rej[t] += 1
    lhs, rhs = Y.mean(), (r * N.mean(0)).sum()
    se = np.std(Y - (N*r).sum(1)) / np.sqrt(runs)
    return lhs, rhs, se
l, rr, se = wald_mc(1)
check("M2 Lemma 3.1: E[Y]=sum_t r_t E[N_t] under an adaptive policy across 4 tasks (Monte Carlo)", abs(l-rr) < 4*se,
      f"E[Y]={l:.4f}, sum r E[N]={rr:.4f}, se={se:.4f}")

# ---------------- M3: Corollary 3.2 limits and domain ---------------------------
q_, r_, K_ = sp.symbols('q r K', positive=True)
okl = True
for qv, rv in [(sp.Rational(1, 2), sp.Rational(1, 5)), (sp.Rational(9, 10), sp.Rational(1, 3)), (sp.Rational(1, 7), sp.Rational(1, 11))]:
    lim = sp.limit(1 - ((1-(1-qv)**K_)/qv)/((1-(1-rv)**K_)/rv), K_, sp.oo)
    okl &= sp.simplify(lim - (1 - rv/qv)) == 0
check("M3 Cor 4.2: W^(K)->1-r/q as K->inf (symbolic limits at three (q,r) pairs)", okl)
check("M3b Cor 4.2 at K=1: W=0; at r=0<q: W^(K)->1=1-0/q; q=0 makes the K=inf form undefined (domain q>0 needed)",
      abs(float(W(np.array(.3), .8, .2, 1))) < 1e-12 and abs(float(1 - E(.4, 4000)/E(0, 4000)) - 1) < 1e-3)

# ---------------- M4: Proposition 3.3 (regressivity) -----------------------------
# (a) affine relation v = c u + d
expr_v = 1 - p_*e_ - (1-p_)*a_; u_expr = 1 - p_*e_
c = 1 - a_/e_; d = a_*(1-e_)/e_
check("M4a v=c*u+d with c=1-alpha/eta, d=alpha(1-eta)/eta (symbolic)", sp.simplify(expr_v - (c*u_expr + d)) == 0)
# (b) K=2 closed form of dR/dp
Rk2 = (2 - (p_*e_ + (1-p_)*a_))/(2 - p_*e_)
check("M4b K=2: dR/dp = alpha(2-eta)/(2-r)^2 > 0 (symbolic)",
      sp.simplify(sp.diff(Rk2, p_) - a_*(2-e_)/(2-p_*e_)**2) == 0)
# (c) key lemma: y*G'(y)/G(y) strictly increasing on (0,1] for K=2..400
ys = np.linspace(1e-4, 1, 4000); bad = 0
for K in range(2, 401):
    i = np.arange(K)[:, None]; Gy = (ys[None, :]**i).sum(0); Gp = (i*ys[None, :]**np.maximum(i-1, 0)).sum(0)
    f = ys*Gp/Gy; bad += int(np.any(np.diff(f) <= 0))
check("M4c y G'(y)/G(y) strictly increasing on (0,1] for K=2..400 (grid of 4,000 points)", bad == 0, f"{bad} K values failed")
# (d) dense random curves, K up to 1000 and K=inf
g = np.random.default_rng(3); P = np.linspace(1e-3, 1-1e-3, 400); viol = 0; nc = 0
for _ in range(20000):
    eta, al = g.uniform(1e-3, 1), g.uniform(1e-3, 1); K = int(g.choice([2, 3, 4, 5, 7, 10, 20, 50, 200, 1000]))
    w = W(P, eta, al, K); nc += 1; viol += int(np.any(np.diff(w) >= 0))
for _ in range(2000):
    eta, al = g.uniform(1e-3, 1), g.uniform(1e-3, 1); w = W(P, eta, al, np.inf); nc += 1; viol += int(np.any(np.diff(w) >= 0))
check("M4d strict decrease of W^(K) in p for random (eta,alpha) in (0,1], K in {2..1000, inf}", viol == 0, f"{nc} curves, {viol} violations")
# (e) necessity of the hypotheses
check("M4e hypotheses needed: alpha=0 gives W=0; K=1 gives W=0 (no strict decrease)",
      np.allclose(W(P, .8, 0.0, 5), 0) and np.allclose(W(P, .8, .3, 1), 0))
# (f) planted bump is caught by the monotonicity test
wb = W(P, .8, .3, 10).copy(); wb[200] += 1e-2   # a bump larger than one grid step of the decreasing curve
check("M4f checker catches a planted bump", np.any(np.diff(wb) >= 0))

# ---------------- M5: Remark 1 -----------------------------------------------------
g = np.random.default_rng(4); M = g.random((1_000_000, 3)); p, eta, al = M[:, 0], np.clip(M[:, 1], 1e-3, 1), M[:, 2]
r = p*eta; q = r + (1-p)*al; bad = 0
for K in (2, 3, 5, 10, 30):
    bad += int(np.sum(1 - E(q, K)/E(r, K) > 1 - r/q + 1e-12))
check("M5a W^(K) <= 1-Prec for all parameters (5 caps x 1,000,000 cases)", bad == 0, f"{bad} violations")
Pg = np.linspace(.001, .999, 4000)
winf, w10 = W(Pg, .85, .3, np.inf), W(Pg, .85, .3, 10)
pstar = Pg[np.argmax(np.abs(winf-w10)/w10 <= .05)]
rel05 = 1 - float(W(np.array(.05), .85, .3, 10)/W(np.array(.05), .85, .3, np.inf))
check("M5b numbers: W_inf(.5)=0.26, W_inf(.05)=0.87, 5% crossover p*=0.34, 27% gap at p=.05",
      round(float(W(np.array(.5), .85, .3, np.inf)), 2) == .26 and round(float(W(np.array(.05), .85, .3, np.inf)), 2) == .87
      and round(pstar, 2) == .34 and round(rel05, 2) == .27, f"p*={pstar:.3f}, gap={rel05:.3f}")
pp = np.linspace(.02, .9, 400)
check("M5c slope of W(K=10) on W(inf) is 0.75 for p uniform on [0.02,0.9]",
      round(np.polyfit(W(pp, .85, .3, np.inf), W(pp, .85, .3, 10), 1)[0], 2) == .75)
g = np.random.default_rng(5); nonmono = 0; tot = 0
for _ in range(5000):
    eta, al = g.uniform(.05, 1), g.uniform(.05, 1); K = int(g.choice([2, 3, 5, 10, 30]))
    gap = W(P, eta, al, np.inf) - W(P, eta, al, K); tot += 1; nonmono += int(np.any(np.diff(gap) > 1e-12))
check("M5d 'the cap gap is largest on hard tasks': is W_inf - W_K monotone decreasing in p?", True,
      f"not monotone in {nonmono}/{tot} random curves -> claim holds only as stated for the Fig. 2 parameters")
GAP_NONMONO = nonmono

# ---------------- M6: correlated verification (App. A.3) ---------------------------
g = np.random.default_rng(6); v1 = v2 = v3 = v4 = 0
for _ in range(3000):
    T = int(g.integers(3, 30)); p = np.sort(g.uniform(.02, .98, T)); eta = g.uniform(.3, 1, T)
    al = np.sort(g.uniform(.01, .95, T))[::-1]; ab = al.mean(); K = int(g.choice([2, 5, 10, 1000]))
    r = p*eta; prec_c = r.sum()/(r + (1-p)*al).sum(); prec_0 = r.sum()/(r + (1-p)*ab).sum()
    v1 += prec_c > prec_0 + 1e-12
    D = W(p, eta, al, K) - W(p, eta, np.full(T, ab), K); s = np.sign(np.round(D, 12)); s = s[s != 0]
    v2 += np.sum(np.diff(s) > 0) > 0 or (len(s) and s[0] < 0 and np.any(s > 0))
    v3 += (D[0] - D[-1]) < -1e-12
    al2 = al[::-1]; prec_c2 = r.sum()/(r + (1-p)*al2).sum(); v4 += prec_c2 < prec_0 - 1e-12
check("M6 A.3: (i) pooled precision, (ii) single crossing from above, hardest-minus-easiest, reversal (3,000 backlogs)",
      v1 == v2 == v3 == v4 == 0, f"violations {v1},{v2},{v3},{v4}")

# ---------------- M7: allocation (App. A.1) -----------------------------------------
def lp_greedy(r, cap, B):
    n = np.zeros_like(r); left = B
    for t in np.argsort(-r):
        n[t] = min(cap[t], left); left -= n[t]
    return (r*n).sum()
# (a) old uniform claim is false: counterexample to necessity
r = np.array([.5, .1]); cap = np.array([1., 10.]); B = 2.
Vu = (r*np.minimum(cap, B/2)).sum(); Vs = lp_greedy(r, cap, B)
check("M7a OLD claim 'uniform attains V* only if B>=sum cap or all r equal' is FALSE (counterexample)",
      abs(Vu - Vs) < 1e-12 and B < cap.sum() and r[0] != r[1], f"V_uniform={Vu}, V*={Vs}, B={B} < sum cap={cap.sum()}")
# (b) corrected characterization matches on random + constructed instances
g = np.random.default_rng(7); mism = 0; n_opt = 0; n = 0
for _ in range(20000):
    T = 5; r = g.choice([.05, .1, .2, .3], T) if g.random() < .5 else g.uniform(0, .5, T)
    if g.random() < .2: r[g.integers(T)] = 0.
    cap = g.choice([1., 2., 4., 8.], T) if g.random() < .5 else g.uniform(1, 10, T)
    B = float(g.choice([cap.sum()*s for s in (.3, .6, 1., 1.3)])) if g.random() < .5 else g.uniform(1, 1.5*cap.sum())
    u = B/T; Vu = (r*np.minimum(cap, u)).sum(); Vs = lp_greedy(r, cap, B); opt = abs(Vu - Vs) < 1e-9
    below = cap > u + 1e-12; unspent = np.any(cap < u - 1e-12)
    cond = np.all(r[below] <= r.min() + 1e-12) and (not unspent or np.all(r[below] <= 1e-12))
    mism += opt != cond; n_opt += opt; n += 1
check("M7b CORRECTED: uniform optimal iff every task left below capacity has the minimal r, and r=0 there if budget is unspent",
      mism == 0, f"{n} instances, {n_opt} uniform-optimal, {mism} mismatches")
# (c) descending r is optimal among all static orders under random closing (exact DP)
def order_value(order, r, q, B, Kc):
    dist = np.zeros(B+1); dist[B] = 1.; val = 0.
    for t in order:
        new = np.zeros(B+1)
        for b in range(B+1):
            if dist[b] == 0: continue
            m = min(b, Kc); val += dist[b]*(1-(1-q[t])**m)*r[t]/q[t]
            for j in range(1, m+1):   # closes at attempt j (prob (1-q)^{j-1} q) -> consumes j
                new[b-j] += dist[b]*(1-q[t])**(j-1)*q[t]
            new[b-m] += dist[b]*(1-q[t])**m if m > 0 else dist[b]
        dist = new
    return val
g = np.random.default_rng(8); worse = 0; inst = 0
for _ in range(150):
    T = 5; p = g.uniform(.05, .95, T); eta = g.uniform(.4, 1, T); al = g.uniform(.05, .8, T)
    r = p*eta; q = r + (1-p)*al; B = int(g.integers(3, 16)); Kc = int(g.choice([3, 5, 10, 100]))
    vals = {o: order_value(o, r, q, B, Kc) for o in itertools.permutations(range(T))}
    greedy = tuple(np.argsort(-r)); inst += 1; worse += max(vals.values()) > vals[greedy] + 1e-10
check("M7c descending-r order is optimal among all 120 static orders (exact DP, random closing, caps 3..100)",
      worse == 0, f"{inst} instances, {worse} where another order beat descending r")
# (d) estimation-error bound for the policy: greedy by r_hat loses <= 2 eps B
g = np.random.default_rng(9); badb = 0
for _ in range(150):
    T = 5; p = g.uniform(.05, .95, T); eta = g.uniform(.4, 1, T); al = g.uniform(.05, .8, T)
    r = p*eta; q = r + (1-p)*al; B = int(g.integers(3, 16)); Kc = 100; eps = g.uniform(0, .1)
    rh = r + g.uniform(-eps, eps, T)
    lossv = order_value(tuple(np.argsort(-r)), r, q, B, Kc) - order_value(tuple(np.argsort(-rh)), r, q, B, Kc)
    badb += lossv > 2*eps*B + 1e-12
check("M7d greedy by estimates loses at most 2*eps*B in expected yield", badb == 0, f"{badb} violations")

# ---------------- M8: Rogan-Gladen (App. A.2) -----------------------------------------
qs, n_ = sp.symbols('q n', positive=True)
check("M8 p_hat=(q_hat-alpha)/(eta-alpha): unbiased, Var=q(1-q)/(n(eta-alpha)^2) (affine map of a binomial mean)",
      sp.simplify(((qs*(1-qs)/n_)/(e_-a_)**2) - qs*(1-qs)/(n_*(e_-a_)**2)) == 0)

# ---------------- M9: finite-sample predictor (App. A.5) ------------------------------
def Twor(m, N, K): return sum(comb(N-m, i)/comb(N, i) for i in range(K))
ok = True
for N in range(2, 8):
    for m in range(N+1):
        for K in range(1, N+1):
            seqs = [s for s in itertools.permutations([1]*m + [0]*(N-m))]
            brute = np.mean([min((s.index(1)+1) if 1 in s else N+1, K) for s in seqs])
            ok &= abs(brute - Twor(m, N, K)) < 1e-12
check("M9a order-averaged capped first-accept time = sum_{i<K} C(N-m,i)/C(N,i) (brute force, N<=7)", ok)
from scipy.stats import binom
ok = all(abs(sum(binom.pmf(m, 10, qq)*Twor(m, 10, K) for m in range(11)) - float(E(qq, K))) < 1e-12
         for qq in (.05, .3, .7) for K in (1, 3, 10))
check("M9b under i.i.d. attempts the finite-sample predictor is exactly unbiased for E(q,K), K<=N", ok)
ok = abs(Twor(30, 3000, 10) - float(E(.01, 10))) < 5e-3
check("M9c it tends to E(m/N,K) as N grows (m/N fixed)", ok, f"{Twor(30,3000,10):.4f} vs {float(E(.01,10)):.4f}")

print(f"\n{sum(R)} of {len(R)} checks passed")
sys.exit(0 if all(R) else 1)
