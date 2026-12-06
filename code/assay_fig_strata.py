#!/usr/bin/env python3
"""Figure 4 of the paper: measured against predicted forfeited fraction by difficulty stratum.

    python3 code/assay_fig_strata.py     # from the supplement root, after assay_v2_T14.py

K = 10, judge input FI, for v1, v3 and v4 (data keys v1_executes, v4_judge_same_family,
v5_judge_cross_family). Source: results_v2/T14/result.json -> strata_ci (fixed-membership
95% repository-bootstrap intervals); the point estimates are asserted equal to the
production stage output results_e11FI/e4b.json. Writes results_v2/figures/fig_forfeit_strata.tex,
a bare tikzpicture using only the paper's colours (okverm) and packages (tikz, pgfplots).
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results_v2", "figures"); os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ A
T14 = json.load(open(os.path.join(ROOT, "results_v2", "T14", "result.json")))
E4B = json.load(open(os.path.join(ROOT, "results_e11FI", "e4b.json")))
CHECKS = [("v1_executes", r"$v_1$ executes"),
          ("v4_judge_same_family", r"$v_3$ same-family"),
          ("v5_judge_cross_family", r"$v_4$ cross-family")]

def panel(i, key, title):
    rows = sorted(T14["strata_ci"][key], key=lambda r: r["p_own"])
    # T14's point estimates must equal the stored production e4b strata
    for r, s in zip(rows, sorted(E4B[key]["strata"], key=lambda s: s["p"])):
        assert abs(r["measured"] - s["measured"]) < 1e-12 and abs(r["predicted"] - s["predicted"]) < 1e-12, key
    meas = " ".join(f"({r['p_own']:.4f},{r['measured']:.4f}) -= (0,{r['measured']-r['measured_ci_fixed'][0]:.4f})"
                    f" += (0,{r['measured_ci_fixed'][1]-r['measured']:.4f})" for r in rows)
    pred = " ".join(f"({r['p_own']:.4f},{r['predicted']:.4f})" for r in rows)
    first, mid = i == 0, i == 1
    at = "" if first else f", at={{(p{i-1}.south east)}}, xshift=2.5mm, anchor=south west"
    opts = [f"name=p{i}{at}"]
    if not first: opts.append("yticklabels={}")
    if first: opts.append(r"ylabel={forfeited fraction $\hat W^{(10)}$}")
    if mid: opts.append(r"xlabel={stratum solve rate $\hat p$}")
    return rf"""\begin{{axis}}[panel, {', '.join(opts)}, title={{{title}}}]
\addplot[okverm, line width=0.9pt, mark=*, mark size=1.3pt,
  mark options={{fill=white, draw=okverm, line width=0.6pt}}]
  coordinates {{{pred}}};
\addplot[only marks, mark=*, mark size=1.5pt, black!85,
  mark options={{fill=black!85, draw=white, line width=0.3pt}},
  error bars/.cd, y dir=both, y explicit,
  error bar style={{black!70, line width=0.5pt}}, error mark options={{rotate=90, mark size=1.2pt, black!70}}]
  coordinates {{{meas}}};
\end{{axis}}"""

fig_a = r"""\begin{tikzpicture}[
  /pgfplots/panel/.style={scale only axis, width=2.13cm, height=2.9cm,
    xmin=-0.04, xmax=1.0, ymin=0, ymax=1.0,
    xtick={0,0.5,1}, xticklabels={0,0.5,1}, ytick={0,0.25,0.5,0.75,1},
    axis lines=left, axis line style={-, black!55, line width=0.5pt},
    tick align=outside, major tick length=2pt, tick style={black!55, line width=0.4pt},
    tick label style={font=\footnotesize}, label style={font=\small},
    title style={font=\footnotesize, yshift=-4pt},
    ymajorgrids, grid style={black!10, line width=0.3pt}, clip=false}]
""" + "\n".join(panel(i, k, t) for i, (k, t) in enumerate(CHECKS)) + r"""
% legend, drawn once in the empty top-right corner of the last panel
\begin{scope}[shift={(p2.north east)}, font=\scriptsize]
  \fill[black!85] (-1.62,-0.17) circle (1.5pt);
  \draw[black!70, line width=0.5pt] (-1.62,-0.27) -- (-1.62,-0.07);
  \node[anchor=west, inner sep=1pt] at (-1.52,-0.17) {measured};
  \draw[okverm, line width=0.9pt] (-1.75,-0.45) -- (-1.49,-0.45);
  \draw[okverm, fill=white, line width=0.6pt] (-1.62,-0.45) circle (1.3pt);
  \node[anchor=west, inner sep=1pt] at (-1.44,-0.45) {predicted};
\end{scope}
\end{tikzpicture}
"""
open(os.path.join(OUT, "fig_forfeit_strata.tex"), "w").write(fig_a)
print("strata (v3 same-family):", [(round(r['p_own'],3), round(r['measured'],2), [round(x,2) for x in r['measured_ci_fixed']], round(r['predicted'],2))
      for r in sorted(T14['strata_ci']['v4_judge_same_family'], key=lambda r: r['p_own'])])
print("wrote", os.path.join(OUT, "fig_forfeit_strata.tex"))
