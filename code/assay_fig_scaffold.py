#!/usr/bin/env python3
"""Figure 3 of the paper: each verifier's false-accept rate, direct vs self-debugging agent.

    python3 code/assay_fig_scaffold.py     # from the supplement root, after stage e2 on e11FI

One row per verifier and solver backbone (judge input FI, results_e11FI/e2.json,
per_agent). Open circle: the direct agent; filled circle: the self-debugging agent
of the same backbone (DeepSeek: a1 -> a2; Claude: a3 -> a4). The verifier is fixed
along a row, so for a judge the judge model is fixed too. Paper labels v1/v3/v4 = data keys v1_executes /
v4_judge_same_family / v5_judge_cross_family. These are each agent's overall rates;
Table 1B of the paper gives the paired contrast on the same tasks.

Writes results_v2/figures/fig_scaffold.tex (a bare tikzpicture; colours okgreen / okblue / okverm).
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results_v2", "figures"); os.makedirs(OUT, exist_ok=True)
E2 = json.load(open(os.path.join(ROOT, "results_e11FI", "e2.json")))

GROUPS = [("v1_executes", "okgreen", r"$v_1$ execution check"),
          ("v4_judge_same_family", "okblue", r"$v_3$ same-family judge"),
          ("v5_judge_cross_family", "okverm", r"$v_4$ cross-family judge")]
PAIRS = [("a1", "a2", "DeepSeek"), ("a3", "a4", "Claude")]

# the values the figure plots; stop if the source disagrees
expect = {"v1_executes": [(0.497, 0.865), (0.656, 0.943)],
          "v4_judge_same_family": [(0.378, 0.574), (0.403, 0.523)],
          "v5_judge_cross_family": [(0.247, 0.358), (0.530, 0.671)]}
for v, rows_ in expect.items():
    for (d, s, _), (ad, as_) in zip(PAIRS, rows_):
        got = (round(E2[v]["per_agent"][d]["alpha"], 3), round(E2[v]["per_agent"][s]["alpha"], 3))
        assert got == (ad, as_), (v, d, s, got)

y, rows, ticks, labels, heads = 0.0, [], [], [], []
for gi, (v, col, name) in enumerate(GROUPS):
    if gi:
        y -= 0.7
    heads.append((y + 0.62, name))
    for d, s, bb in PAIRS:
        a0 = E2[v]["per_agent"][d]["alpha"]; a1 = E2[v]["per_agent"][s]["alpha"]
        rows.append((y, a0, a1, col)); ticks.append(y); labels.append(bb)
        y -= 1
ymin, ymax = y + 0.45, 0.95

seg = "\n".join(rf"\draw[{c}, line width=1.4pt] (axis cs:{a0:.4f},{yy:.2f}) -- (axis cs:{a1:.4f},{yy:.2f});"
                for yy, a0, a1, c in rows)
dots = "\n".join(rf"\filldraw[draw={c}, fill=white, line width=0.9pt] (axis cs:{a0:.4f},{yy:.2f}) circle (2.1pt);"
                 rf" \filldraw[draw={c}, fill={c}, line width=0.9pt] (axis cs:{a1:.4f},{yy:.2f}) circle (2.1pt);"
                 for yy, a0, a1, c in rows)
dl = "\n".join(rf"\node[font=\scriptsize, anchor=west, inner sep=1pt] at (axis cs:{a1 + 0.018:.4f},{yy:.2f}) {{$+{a1 - a0:.2f}$}};"
               for yy, a0, a1, c in rows)
hd = "\n".join(rf"\node[font=\scriptsize\itshape, anchor=west, inner sep=0pt] at (axis cs:0.2,{yy:.2f}) {{{n}}};"
               for yy, n in heads)
legend = r"""\filldraw[draw=black!70, fill=white, line width=0.9pt] ([xshift=3pt]rel axis cs:-0.30,-0.16) circle (2.1pt);
\node[font=\scriptsize, anchor=west, inner sep=1pt] at ([xshift=7pt]rel axis cs:-0.30,-0.16) {direct};
\filldraw[draw=black!70, fill=black!70, line width=0.9pt] ([xshift=3pt]rel axis cs:-0.30,-0.27) circle (2.1pt);
\node[font=\scriptsize, anchor=west, inner sep=1pt] at ([xshift=7pt]rel axis cs:-0.30,-0.27) {self-debugging};"""

fig = (r"""\begin{tikzpicture}
\begin{axis}[scale only axis, width=0.72\columnwidth, height=3.6cm,
  xmin=0.2, xmax=1.0, ymin=""" + f"{ymin:.2f}" + ", ymax=" + f"{ymax:.2f}" + r""",
  xtick={0.2,0.4,0.6,0.8,1.0}, xlabel={false-accept rate $\hat\alpha$},
  ytick={""" + ",".join(f"{t:.2f}" for t in ticks) + "}, yticklabels={" + ",".join(labels) + r"""},
  y tick label style={font=\scriptsize}, x tick label style={font=\footnotesize}, label style={font=\small},
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, ytick style={draw=none},
  xmajorgrids, grid style={black!8, line width=0.3pt},
  tick align=outside, major tick length=2pt, tick style={black!55, line width=0.4pt},
  axis line style={-, black!55, line width=0.5pt}, clip=false]
""" + hd + "\n" + seg + "\n" + dots + "\n" + legend + r"""
\end{axis}
\end{tikzpicture}
""")
open(os.path.join(OUT, "fig_scaffold.tex"), "w").write(fig)
print("wrote fig_scaffold.tex:", len(rows), "rows")
