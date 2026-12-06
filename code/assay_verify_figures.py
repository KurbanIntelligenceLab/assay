#!/usr/bin/env python3
"""Verify every quantity drawn or quoted in the paper's figures.

Part A (numpy only): recompute Figure 2 from Eq. (1) and every number the
caption, Remark 1 and the introduction attach to it; replay the Figure 1
example under the reference-check definition of Algorithm 1.
Part B (optional, needs PyMuPDF and a built PDF): audit the rendered figures,
covering font sizes, column bounds, text-line collisions (Liang-Barsky, validated
on a planted violation), arrow crossings, and whether the drawn Figure 2 curves
match Eq. (1).

Usage:  python assay_verify_figures.py [--pdf assay_main_clean.pdf]
Exit code 0 only if every check passes.
"""
import sys, argparse, re
import numpy as np

ETA, ALPHA = 0.85, 0.30          # Figure 2 parameters
XMAX = 1.0                       # Figure 2 x-axis upper limit
RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok))); print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

def E(x, K):
    """Expected attempts until closure at per-attempt close rate x, capped at K."""
    x = np.asarray(x, float)
    if np.isinf(K): return 1.0 / x
    return (1 - (1 - x) ** K) / x

def W(p, K, eta=ETA, alpha=ALPHA):
    r = p * eta; q = r + (1 - p) * alpha
    return 1 - E(q, K) / E(r, K)

def part_a():
    p = np.linspace(0.005, 0.999, 4000)
    for K in (np.inf, 10, 3):
        w = W(p, K)
        check(f"Fig2: W^(K={K}) strictly decreasing on (0,1)", np.all(np.diff(w) < 0))
        check(f"Fig2: W^(K={K}) within [0,1]", np.all((w >= 0) & (w <= 1)))
    for K in (10, 3):
        gap = W(p, np.inf) - W(p, K)
        check(f"Fig2 caption: cap keeps W below its limit (K={K})", np.all(gap >= -1e-12))
        check(f"Fig2 caption: gap largest on hard tasks, decreasing in p (K={K})", np.all(np.diff(gap) < 0),
              f"gap(0.005)={gap[0]:.3f}, gap(0.999)={gap[-1]:.4f}")
    rel = (W(p, np.inf) - W(p, 10)) / W(p, 10)
    pstar = p[np.argmax(rel <= 0.05)]
    check("Fig2/Remark 1: limit within 5% of K=10 exactly for p >= 0.34", abs(pstar - 0.341) < 0.002 and np.all(rel[p >= pstar] <= 0.05),
          f"p*={pstar:.4f}")
    w05, w005 = W(0.5, np.inf), W(0.05, np.inf)
    check("Fig. 2: at p=0.5 the limit forfeits 0.26", abs(w05 - 0.26) < 0.005, f"{w05:.4f}")
    check("Fig. 2: the open dot, p=0.05 with no cap, forfeits 0.87", abs(w005 - 0.87) < 0.005, f"{w005:.4f}")
    below = (W(0.05, np.inf) - W(0.05, 10)) / W(0.05, np.inf)
    check("Remark 1: at p=0.05 the K=10 value is 27% below the limit", abs(below - 0.27) < 0.005, f"{below:.4f}")
    # Figure 1 example: six attempts, (correct, accepted by the check)
    seq = [(0, 0), (0, 0), (0, 1), (0, 0), (0, 0), (1, 1)]
    real = next(j for j, (c, a) in enumerate(seq, 1) if a)            # closes at first accept
    ref = next(j for j, (c, a) in enumerate(seq, 1) if a and c)        # accepts iff check accepts and correct
    shipped_correct_real = seq[real - 1][0] == 1
    check("Fig1: real check closes at attempt 3 and ships a wrong result", real == 3 and not shipped_correct_real)
    check("Fig1: reference check closes at attempt 6 with a correct result", ref == 6 and seq[ref - 1][0] == 1)
    check("Fig1: released attempts 3 and forfeited fraction 3/6", (ref - real) == 3 and abs(1 - real / ref - 0.5) < 1e-12)
    # Figure 1(b): expected attempts at K=10 for a hard (p=0.05) and an easy (p=0.5) task
    for p_, lab in ((0.05, "5.3 of 8.3 (64%)"), (0.5, "0.6 of 2.3 (26%)")):
        r_ = p_ * ETA; q_ = r_ + (1 - p_) * ALPHA; er, eq = float(E(r_, 10)), float(E(q_, 10))
        got = f"{er - eq:.1f} of {er:.1f} ({100 * (1 - eq / er):.0f}%)"
        check(f"Fig1(b): p={p_} label equals Eq. (1) at K=10", got == lab, f"({got})")
    lim = [float(W(0.05, np.inf)), float(W(0.5, np.inf))]
    check("Fig1 caption: with no cap, 87% and 26%", [round(100 * x) for x in lim] == [87, 26], f"{lim}")

# ---------------------------------------------------------------- Part B
def liang_barsky(x0, y0, x1, y1, r, pad=0.0):
    """True if segment (x0,y0)-(x1,y1) enters rectangle r (fitz.Rect), shrunk by pad."""
    xmin, ymin, xmax, ymax = r.x0 + pad, r.y0 + pad, r.x1 - pad, r.y1 - pad
    if xmin >= xmax or ymin >= ymax: return False
    dx, dy = x1 - x0, y1 - y0; t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if pp == 0:
            if qq < 0: return False
        else:
            t = qq / pp
            if pp < 0: t0 = max(t0, t)
            else: t1 = min(t1, t)
            if t0 > t1: return False
    return True

def seg_cross(a, b, c, d):
    def o(p, q, r): return np.sign((q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0]))
    return o(a,b,c)*o(a,b,d) < 0 and o(c,d,a)*o(c,d,b) < 0

def part_b(pdf):
    import pymupdf as fitz
    doc = fitz.open(pdf)
    # planted-violation validation of the collision test before trusting it
    R = fitz.Rect(10, 10, 30, 20)
    check("checker: planted segment through a label is detected", liang_barsky(0, 15, 40, 15, R))
    check("checker: segment beside a label is not flagged", not liang_barsky(0, 25, 40, 25, R))
    check("checker: planted crossing arrows are detected", seg_cross((0,0),(10,10),(0,10),(10,0)))
    for tag in ("Figure 1:", "Figure 2:"):
        hit = [(i, b) for i, pg in enumerate(doc) for b in pg.get_text("blocks") if b[4].startswith(tag)]
        if not hit: check(f"{tag} found in PDF", False); continue
        i, b = hit[0]; pg = doc[i]; cap = fitz.Rect(b[:4]); half = pg.rect.width / 2
        left = cap.x0 < half - 20
        colx0, colx1 = (54, half - 6) if left else (half + 6, pg.rect.width - 54)
        drs = [d for d in pg.get_drawings() if d["rect"].y1 <= cap.y0 + 1 and d["rect"].y0 > cap.y0 - 300
               and d["rect"].x0 >= colx0 - 30 and d["rect"].x1 <= colx1 + 30]
        # clip to the figure's own column so body text of the other column is never counted
        region = fitz.Rect(colx0 - 2, min(d["rect"].y0 for d in drs) - 4, colx1 + 2, cap.y0 - 1)
        spans = [s for bl in pg.get_text("dict", clip=region)["blocks"] for l in bl.get("lines", []) for s in l["spans"]
                 if s["text"].strip()]
        # spans of one or two glyphs are sub/superscripts or delimiters; the rest are labels
        main = [s["size"] for s in spans if len(s["text"].strip()) >= 3]
        subs = [s["size"] for s in spans if len(s["text"].strip()) < 3]
        check(f"{tag} main text >= 7.9 pt at final size", main and min(main) >= 7.9,
              f"(main min {min(main) if main else 'n/a'} pt; sub/superscripts min {min(subs) if subs else 'none'} pt)")
        inside = all(colx0 - 1 <= d["rect"].x0 and d["rect"].x1 <= colx1 + 1 for d in drs) and \
                 all(colx0 - 1 <= fitz.Rect(s["bbox"]).x0 and fitz.Rect(s["bbox"]).x1 <= colx1 + 1 for s in spans)
        check(f"{tag} stays inside its column (no gutter bleed)", inside)
        # dark strokes only: light grid lines (gray!18) sit under white-filled labels by design
        segs = []
        for d in drs:
            col = d.get("color")
            if col is None or min(col) > 0.75: continue
            for it in d["items"]:
                if it[0] == "l": segs.append((it[1].x, it[1].y, it[2].x, it[2].y))
                elif it[0] == "c": segs.append((it[1].x, it[1].y, it[4].x, it[4].y))
        hits = []
        for s in spans:
            r = fitz.Rect(s["bbox"])
            for (x0, y0, x1, y1) in segs:
                if liang_barsky(x0, y0, x1, y1, r, pad=0.8): hits.append(s["text"].strip()[:18]); break
        check(f"{tag} no stroke crosses a text label", not hits, f"{hits[:5]}")
        if tag == "Figure 2:":
            verify_curves(pg, drs)
        if tag == "Figure 1:":
            txt = re.sub(r"\s+", "", "".join(x["text"] for x in spans))   # math digits come as separate spans
            check("Fig1(b): rendered labels match Eq. (1)", "5.3of8.3(64%)" in txt and "0.6of2.3(26%)" in txt)
            verify_bars(drs)

def verify_bars(drs):
    """Figure 1(b): drawn bar lengths must be proportional to E(q,K) and E(r,K)."""
    grey = [d["rect"] for d in drs if d.get("fill") and all(abs(c - 0.78) < 0.03 for c in d["fill"])]
    verm = [d["rect"] for d in drs if d.get("color") and abs(d["color"][0] - 0.835) < 0.03 and d["rect"].height > 5
            and d["rect"].width > 3 and abs(d["rect"].height - 9.6) < 3]
    ok = len(grey) == 2 and len(verm) >= 2
    if ok:
        rows = []
        for g in sorted(grey, key=lambda r: r.y0):
            v = min(verm, key=lambda r: abs(r.y0 - g.y0))
            rows.append((g.x0, g.width, v.x1 - g.x0))
        ok = abs(rows[0][0] - rows[1][0]) < 0.5
        want = []
        for p_ in (0.05, 0.5):
            r_ = p_ * ETA; q_ = r_ + (1 - p_) * ALPHA; want.append((float(E(q_, 10)), float(E(r_, 10))))
        for (x0, used, total), (eq, er) in zip(rows, want):
            ok &= abs(used / total - eq / er) < 0.01
        ok &= abs(rows[0][2] / rows[1][2] - want[0][1] / want[1][1]) < 0.01
    check("Fig1(b): drawn bars proportional to E(q,10) and E(r,10), common baseline", ok,
          f"(grey {len(grey)}, outlined {len(verm)})")

def verify_curves(pg, drs):
    """Map the drawn curves and markers of Figure 2 back to data space and compare with Eq. (1)."""
    import pymupdf as fitz
    # frame: the horizontal grid lines sit at y = 0, 0.25, ..., 1 and span x = 0..XMAX
    grids = [d for d in drs if len(d["items"]) >= 4 and all(it[0] == "l" and abs(it[1].y - it[2].y) < 0.01 for it in d["items"])]
    if grids:
        g = max(grids, key=lambda d: d["rect"].get_area()); frame = g["rect"]
    else:
        frame = max((d for d in drs if d["rect"].width > 100 and d["rect"].height > 40), key=lambda d: d["rect"].get_area())["rect"]
    def to_data(pt): return (XMAX * (pt.x - frame.x0) / frame.width, (frame.y1 - pt.y) / frame.height)
    # curves: stroked polylines with many segments and no fill (the shaded gap is a filled path)
    polys = [d for d in drs if sum(1 for it in d["items"] if it[0] == "l") >= 40 and d.get("fill") is None and d.get("color") is not None]
    found = {}
    for d in polys:
        pts = [to_data(it[1]) for it in d["items"] if it[0] == "l"]
        xs = np.array([u for u, _ in pts]); ys = np.array([v for _, v in pts])
        best = min(((np.max(np.abs(ys - W(np.clip(xs, 1e-4, 1), K))), K) for K in (np.inf, 10, 3)))
        found.setdefault(best[1], []).append(best[0])
    for K in (np.inf, 10, 3):
        err = max(found.get(K, [np.inf]))
        check(f"Fig2: drawn K={K} curve matches Eq. (1)", err < 0.01, f"(max |drawn - Eq.1| = {err:.4f} in W units)")
    # markers: small round glyphs; filled vermillion on K=10 at p=0.05 and 0.5, open on K=inf at p=0.05
    small = [d for d in drs if 2.0 < d["rect"].width < 6.5 and 2.0 < d["rect"].height < 6.5 and d.get("fill") is not None]
    cen = [(to_data(fitz.Point((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2)), d["fill"]) for d in small]
    red = sorted([c for c, f in cen if f[0] > 0.7 and f[1] < 0.5], key=lambda c: c[0])
    opn = [c for c, f in cen if min(f) > 0.95]
    ok = len(red) == 2 and all(abs(x - px) < 0.01 and abs(y - float(W(px, 10))) < 0.012 for (x, y), px in zip(red, (0.05, 0.5)))
    check("Fig2: filled dots sit on the K=10 curve at the Figure 1(b) tasks", ok, f"({[(round(x,3), round(y,3)) for x, y in red]})")
    ok2 = len(opn) >= 1 and any(abs(x - 0.05) < 0.01 and abs(y - float(W(0.05, np.inf))) < 0.012 for x, y in opn)
    check("Fig2: open dot sits on the K=inf curve at p=0.05 (0.87)", ok2, f"({[(round(x,3), round(y,3)) for x, y in opn][:3]})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pdf"); ap.add_argument("--fig2-xmax", type=float, default=1.0)
    a = ap.parse_args(); XMAX = a.fig2_xmax
    part_a()
    if a.pdf: part_b(a.pdf)
    n = sum(ok for _, ok in RESULTS); print(f"\n{n}/{len(RESULTS)} checks pass")
    sys.exit(0 if n == len(RESULTS) else 1)
