"""
fig3_slowing.py -- Figure 3: critical slowing of the energy exchange just below theta_c.

For three couplings (kappa/w0^2 = 0.025, 0.05, 0.10):
  1. locate theta_c very precisely (to ~1e-8 deg) with the same integrator and step,
  2. start at theta = theta_c - delta with delta = 1e-6 ... 3 deg (log spaced),
  3. measure the swap time three ways (see pm.swap_times):
       Tmax = time of the first full transfer (dossier's definition, Table 3)
       T90  = first time s2 >= 0.9
       T50  = first time s2 >= 0.5
  4. fit  T = A - B ln(delta/deg)  for delta <= 0.3 deg and report slope B and R^2.

Theory to compare with (averaged 'dimer' equations, see 04-code-check.md):
  near the threshold the slow motion passes close to a saddle point (equal energies,
  in-phase swing). The time spent there grows like (1/lambda) ln(1/delta) with
  lambda = kappa/w0 (real time). So B_theory = w0/kappa for Tmax and T90, and about
  half of that for T50 (s2 crosses 50% in the MIDDLE of the slow passage).
  In units of the linear swap time T_lin = pi/(w2-w1) ~ pi w0/kappa this gives a
  universal slope 1/pi = 0.318 -> the three couplings should collapse.

Outputs: data/slowing_scan.csv, data/slowing_fits.csv, figures/fig3_slowing.png
Run time: about 3 minutes.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")

K_LIST = np.array([0.025, 0.05, 0.10])
BRACKETS = [(52.3, 52.5), (75.8, 76.0), (113.7, 113.9)]   # from fig2 (0.001-deg values)

# ---- 1. precise thresholds ----
tc, lo, hi = pm.find_theta_c(K_LIST, [b[0] for b in BRACKETS], [b[1] for b in BRACKETS],
                             tol_deg=1e-8, verbose=True)
print("theta_c:", np.array2string(tc, precision=9))
# step-size check of the precise threshold (h/2)
tc_half = pm.find_theta_c([0.05], [lo[1] - 1e-4], [hi[1] + 1e-4], tol_deg=1e-8, h=pm.T0 / 800)[0][0]
print(f"kappa 0.05: theta_c(h=T0/400) = {tc[1]:.9f}, theta_c(h=T0/800) = {tc_half:.9f}, "
      f"shift {tc_half - tc[1]:.1e} deg")

# ---- 2./3. scans ----
deltas = np.logspace(-6, np.log10(3.0), 30)        # deg below theta_c
angles = (tc[:, None] - deltas[None, :]).ravel()
kappas = np.repeat(K_LIST, len(deltas)) * pm.W0**2
t_end = 3.2 * 2 * (pm.W0 / K_LIST.min()) * (np.log(1e6) + 3)    # generous: 3 x expected T50
T50, T90, Tmax = pm.swap_times(angles, kappas, t_end)
T50, T90, Tmax = (x.reshape(len(K_LIST), len(deltas)) for x in (T50, T90, Tmax))
assert not np.isnan(Tmax).any(), "some runs did not swap: increase t_end"

rows = []
for i, k in enumerate(K_LIST):
    for j, d in enumerate(deltas):
        rows.append([k, tc[i], d, tc[i] - d, T50[i, j], T90[i, j], Tmax[i, j],
                     Tmax[i, j] / pm.linear_swap_time(k)])
np.savetxt(os.path.join(DATA, "slowing_scan.csv"), np.array(rows), delimiter=",",
           header="kappa_over_w0sq,theta_c_deg,delta_deg,start_deg,T50_s,T90_s,Tmax_s,Tmax_over_Tlin",
           comments="", fmt="%.10g")

# ---- 4. fits ----
def fit_log(x_delta, T):
    """least squares T = A + B * (-ln delta); returns A, B, R^2"""
    X = -np.log(x_delta)
    B, A = np.polyfit(X, T, 1)
    resid = T - (A + B * X)
    R2 = 1 - np.sum(resid**2) / np.sum((T - T.mean())**2)
    return A, B, R2

# Fit range: delta <= 0.3 deg (asymptotic region), and only where T grows smoothly.
# At strong coupling the slow separatrix is replaced by a thin CHAOTIC layer: very close
# to theta_c the swap time jumps around irregularly. We detect that region (going from
# large to small delta, the first point where T DROPS by more than 2 s) and exclude it.
def regular_mask(T):
    """True where T(delta) grows smoothly. Walking from large to small delta, the swap
    time should rise by a roughly constant amount per point; the first point that drops
    (by > 2 s) or jumps up (by > 3x the typical rise + 2 s) starts the irregular region."""
    ok = np.ones(len(T), bool)
    rises = T[:-1] - T[1:]                                   # rise when stepping to smaller delta
    typical = np.median(rises[(deltas[:-1] >= 1e-3) & (deltas[:-1] <= 0.3)])
    for j in range(len(T) - 2, -1, -1):                      # deltas are increasing -> walk downwards
        d = T[j] - T[j + 1]
        if d < -2.0 or d > 3 * typical + 2.0:
            ok[: j + 1] = False
            break
    return ok

masks = [regular_mask(Tmax[i]) & regular_mask(T50[i]) for i in range(len(K_LIST))]
for i, k in enumerate(K_LIST):
    if not masks[i].all():
        print(f"kappa {k}: irregular (chaotic-layer) swap times for delta <= "
              f"{deltas[~masks[i]].max():.1e} deg -> excluded from the fit")
    else:
        print(f"kappa {k}: swap time grows smoothly down to delta = {deltas[0]:.0e} deg")
fit_rows = []
print("\n kappa   measure  slope B (s per e-fold)  theory w0/kappa  ratio   R^2      B/T_lin (theory 1/pi=0.318)")
for i, k in enumerate(K_LIST):
    Tl = pm.linear_swap_time(k)
    B_th = pm.W0 / (k * pm.W0**2)
    for name, T in [("Tmax", Tmax[i]), ("T90", T90[i]), ("T50", T50[i])]:
        sel = (deltas <= 0.3) & masks[i]
        A, B, R2 = fit_log(deltas[sel], T[sel])
        th = B_th if name != "T50" else B_th / 2
        fit_rows.append([k, {"Tmax": 0, "T90": 1, "T50": 2}[name], A, B, R2, th, B / Tl])
        print(f" {k:5.3f}   {name:5s}   {B:8.3f}               {th:8.3f}        {B/th:5.3f}  {R2:.5f}  {B/Tl:.4f}")
# extra: does a POWER law fit equally well?  T = C delta^-p  (log-log straight line)
print("\n power-law check (log T vs log delta), Tmax:")
for i, k in enumerate(K_LIST):
    sel = (deltas <= 0.3) & masks[i]
    p, c = np.polyfit(np.log(deltas[sel]), np.log(Tmax[i][sel]), 1)
    pred = np.exp(c) * deltas[sel] ** p
    R2p = 1 - np.sum((Tmax[i][sel] - pred) ** 2) / np.sum((Tmax[i][sel] - Tmax[i][sel].mean()) ** 2)
    print(f"   kappa {k}: exponent {-p:.3f}, R^2 = {R2p:.4f}")
    fit_rows.append([k, 9, c, -p, R2p, np.nan, np.nan])
np.savetxt(os.path.join(DATA, "slowing_fits.csv"), np.array(fit_rows), delimiter=",",
           header="kappa_over_w0sq,measure(0=Tmax;1=T90;2=T50;9=powerlaw_Tmax),intercept_A,slope_B,R2,"
                  "B_theory,B_over_Tlin", comments="", fmt="%.6g")

# ---- figure ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
mk = ["o", "s", "^"]
cols = ["tab:blue", "tab:orange", "tab:green"]
for i, k in enumerate(K_LIST):
    m = masks[i]
    sel = (deltas <= 0.3) & m
    Tl = pm.linear_swap_time(k)
    ax[0].semilogx(deltas[m], Tmax[i][m], mk[i], color=cols[i], ms=4,
                   label=fr"$\kappa={k}\,\omega_0^2$ ($\theta_c$={tc[i]:.3f}°)")
    ax[0].semilogx(deltas[~m], Tmax[i][~m], mk[i], color=cols[i], mfc="none", ms=4)
    A, B, R2 = fit_log(deltas[sel], Tmax[i][sel])
    ax[0].semilogx(deltas[sel], A - B * np.log(deltas[sel]), "k-", lw=0.7)
    ax[1].semilogx(deltas[m], Tmax[i][m] / Tl, mk[i], color=cols[i], ms=4, label=fr"$\kappa={k}\,\omega_0^2$")
ax[0].set_ylim(0, 270)
ax[0].text(1.3e-6, 8, "open symbols ($\\kappa=0.1\\,\\omega_0^2$): irregular,\nexcluded from fit, some off scale", fontsize=7)  # pass 3: moved off the legend
xx = np.logspace(-6, -0.5, 10)
A0 = np.mean([fit_log(deltas[(deltas <= 0.3) & masks[i]],
                      Tmax[i][(deltas <= 0.3) & masks[i]] / pm.linear_swap_time(k))[0]
              for i, k in enumerate(K_LIST)])
ax[1].semilogx(xx, A0 - np.log(xx) / np.pi, "k--", lw=1, label=r"slope $1/\pi$ (theory)")
ax[0].set_xlabel(r"distance below threshold $\theta_c-\theta_0$ (deg)")
ax[0].set_ylabel(r"swap time $T_{\rm swap}$ (s)")
ax[0].set_title("(a) first full transfer; lines = log fits")
ax[0].legend(fontsize=8)
ax[1].set_xlabel(r"$\theta_c-\theta_0$ (deg)")
ax[1].set_ylabel(r"$T_{\rm swap}/T_{\rm lin}$,  $T_{\rm lin}=\pi/(\omega_2-\omega_1)$")
ax[1].set_title("(b) collapse")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig3_slowing.png"), dpi=150)
print("fig3 done")
