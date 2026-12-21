"""Step 5: misclassification algebra.

(a) Direction of bias. Let Y be the true label, Yt the gold label, and suppose
    gold flips with probability f in each direction, independently of the
    verifier decision A given Y (non-differential). With p = P(Y=1):
        pt          = p(1-f) + (1-p) f                     (observed correct share)
        alpha_obs   = [alpha (1-p)(1-f) + eta p f] / (1 - pt)
        eta_obs     = [eta p (1-f) + alpha (1-p) f] / pt
        eta_obs - alpha_obs = (eta - alpha) * p(1-p)(1-2f) / (pt (1-pt))
    so for eta > alpha symmetric noise pulls alpha_obs UP and eta_obs DOWN and
    shrinks the margin toward 0. Read the other way: if the logged gold carries
    such noise, the true alpha is lower and the true margin larger than reported.

(b) De-noising: invert the 2x2 system to get the true (eta, alpha) implied by
    the logged counts for an assumed f in the figure-task gold (non-figure gold
    taken as exact), then pool with the non-figure counts.

(c) Manual-review correction: if a share e of the attempts counted as false
    accepts are really correct (manual review: 5 of 20, e = 0.25, Wilson 95%
    [0.11, 0.47]), each judge's alpha and eta become
        alpha' = FA (1-e) / (nW - e FA),   eta' = (TA + e FA) / (nC + e FA).
    Applied to each judge's own false accepts (an upper bound on the effect on
    that judge, since the review sample's composition is not recorded here).
"""
import json
import math

import numpy as np

from lib import *

D = load()
ana = D["ana"]
C = D["C"][ana]
A = D["A"][:, ana]
fig = np.broadcast_to(D["fig"][ana][:, None], C.shape)


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


out = {"bias_formula": "eta_obs - alpha_obs = (eta - alpha) * p(1-p)(1-2f) / (pt(1-pt)); alpha_obs biased up, eta_obs down"}

# (a) forward: attenuation factor at the logged correct share
p_obs = C.mean()
out["attenuation_factor_if_logged_were_true_and_noise_added"] = {}
for f in [0.05, 0.10, 0.15, 0.20, 0.25]:
    pt = p_obs * (1 - f) + (1 - p_obs) * f
    fac = p_obs * (1 - p_obs) * (1 - 2 * f) / (pt * (1 - pt))
    al = {}
    for v in range(5):
        eta, alpha = A[v][C].mean(), A[v][~C].mean()
        al[VNAMES[v]] = round(float((alpha * (1 - p_obs) * (1 - f) + eta * p_obs * f) / (1 - pt)), 4)
    out["attenuation_factor_if_logged_were_true_and_noise_added"][str(f)] = {
        "margin_factor_all_tasks": round(float(fac), 4), "expected_alpha_obs_all_tasks": al}

# (b) de-noise figure-task gold for assumed f
out["implied_true_rates_if_figure_gold_has_symmetric_noise_f"] = {}
for f in [0.05, 0.10, 0.15, 0.20, 0.25]:
    row = {}
    for v in range(5):
        a = A[v]
        # figure part: observed joint counts
        a1 = (a & C & fig).sum(); a0 = (a & ~C & fig).sum()          # accepted & labelled 1/0
        n1 = (C & fig).sum(); n0 = (~C & fig).sum()
        x = ((1 - f) * a1 - f * a0) / (1 - 2 * f)    # accepted & truly correct
        y = ((1 - f) * a0 - f * a1) / (1 - 2 * f)    # accepted & truly wrong
        m1 = ((1 - f) * n1 - f * n0) / (1 - 2 * f)   # truly correct
        m0 = ((1 - f) * n0 - f * n1) / (1 - 2 * f)
        # add exact non-figure part
        x += (a & C & ~fig).sum(); y += (a & ~C & ~fig).sum()
        m1 += (C & ~fig).sum(); m0 += (~C & ~fig).sum()
        eta, alpha = x / m1, y / m0
        row[VNAMES[v]] = {"eta": round(float(eta), 4), "alpha": round(float(alpha), 4),
                          "margin": round(float(eta - alpha), 4),
                          "feasible": bool(0 <= eta <= 1 and 0 <= alpha <= 1)}
    out["implied_true_rates_if_figure_gold_has_symmetric_noise_f"][str(f)] = row

# (c) manual review correction
lo, hi = wilson(5, 20)
out["manual_review"] = {"disputable": 5, "reviewed": 20, "share": 0.25,
                        "wilson95": [round(lo, 4), round(hi, 4)], "corrected": {}}
nC, nW = C.sum(), (~C).sum()
for e in [lo, 0.25, hi]:
    row = {}
    for v in range(5):
        FA = (A[v] & ~C).sum(); TA = (A[v] & C).sum()
        al = FA * (1 - e) / (nW - e * FA); et = (TA + e * FA) / (nC + e * FA)
        row[VNAMES[v]] = {"eta": round(float(et), 4), "alpha": round(float(al), 4), "margin": round(float(et - al), 4)}
    out["manual_review"]["corrected"][f"e={e:.3f}"] = row

# (d) Table-1B delta alpha de-noised for assumed symmetric figure-gold noise f
#     (2x2 inversion done separately within each agent's matched pairs), and the
#     side check: delta alpha among attempts that wrote their declared output.
des = Design(D)
agC = C; figp = D["fig"][ana]
out["table1B_delta_alpha_denoised_figure_noise"] = {}
for f in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
    row = []
    for i_d, i_s in des.t1b:
        for v in JUDGES:
            al = []
            for ii in (i_d, i_s):
                a, c, fg = A[v][ii], C[ii], np.broadcast_to(figp[ii][:, None], C[ii].shape)
                a1 = (a & c & fg).sum(); a0 = (a & ~c & fg).sum()
                n1 = (c & fg).sum(); n0 = (~c & fg).sum()
                y = ((1 - f) * a0 - f * a1) / (1 - 2 * f) + (a & ~c & ~fg).sum()
                m0 = ((1 - f) * n0 - f * n1) / (1 - 2 * f) + (~c & ~fg).sum()
                al.append(y / m0)
            row.append(round(float(al[1] - al[0]), 4))
    out["table1B_delta_alpha_denoised_figure_noise"][str(f)] = dict(zip(T1B_NAMES, row))
E = D["elig"][ana]
row = []
for i_d, i_s in des.t1b:
    for v in JUDGES:
        al = [(A[v][ii] & ~C[ii] & E[ii]).sum() / (~C[ii] & E[ii]).sum() for ii in (i_d, i_s)]
        row.append(round(float(al[1] - al[0]), 4))
out["side_check_table1B_delta_alpha_among_attempts_that_wrote_output"] = dict(zip(T1B_NAMES, row))
row = []
for i_d, i_s in des.t1b:
    row.append([round(float((~C[ii] & E[ii]).sum() / (~C[ii]).sum()), 4) for ii in (i_d, i_s)])
out["side_check_share_of_wrong_attempts_that_wrote_output_direct_vs_selfdebug"] = dict(zip(["DeepSeek", "Claude"], row))

json.dump(out, open("/home/claude/rb/out/ws1_labels/analytic_results.json", "w"), indent=1)
for k in ("table1B_delta_alpha_denoised_figure_noise", "side_check_table1B_delta_alpha_among_attempts_that_wrote_output",
          "side_check_share_of_wrong_attempts_that_wrote_output_direct_vs_selfdebug", "manual_review"):
    print(k, json.dumps(out[k], indent=1))
