"""
fig2_threshold_map.py -- Figure 2: threshold theta_c against coupling kappa (dossier Table 4).

Steps: (1) coarse 0.5-deg scan around the estimate (10) to bracket theta_c for each kappa,
       (2) grid refinement down to 0.001 deg (pm.find_theta_c).
Also includes kappa = 0.075 w0^2 (needed by the memory-gap map, fig4).

Pass 2: the published theory curves are added (Manevitch-Romeo Eq. 14 rescaled, Kovaleva Eq. 4.3,
in-phase instability M&R 13 = Kovaleva 4.2) plus the exact pitchfork from a Hill test.

Outputs: data/threshold_vs_coupling.csv, data/theory_thresholds.csv, data/pitchfork_vs_coupling.csv,
         figures/fig2_threshold_map.png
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

K_LIST = np.array([0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.075, 0.10])
DOSSIER = {0.005: 23.0, 0.0075: 28.3, 0.01: 32.7, 0.015: 40.2, 0.02: 46.6, 0.025: 52.4,
           0.035: 62.6, 0.05: 75.9, 0.07: 91.7, 0.10: 113.8}

# ---- (1) coarse scan: 0.5 deg steps from 0.95*estimate to 1.25*estimate ----
est = pm.estimate_theta_c_deg(K_LIST)
lo = np.zeros(len(K_LIST))
hi = np.zeros(len(K_LIST))
grids = [np.arange(np.floor(0.95 * e), np.ceil(1.25 * e) + 0.01, 0.5) for e in est]
all_angles = np.concatenate(grids)
all_kappas = np.concatenate([np.full(len(g), k) for g, k in zip(grids, K_LIST)]) * pm.W0**2
t_end = 8 * pm.linear_swap_time(K_LIST).max()
best, _ = pm.max_share(all_angles, all_kappas, t_end)
start = 0
for i, g in enumerate(grids):
    b = best[start:start + len(g)]
    start += len(g)
    j = np.where(b < 0.5)[0][0]          # first angle that no longer transfers half the energy
    assert j > 0, "bracket failed: widen the coarse grid"
    lo[i], hi[i] = g[j - 1], g[j]
print("coarse brackets:", list(zip(lo, hi)))

# ---- (2) refine ----
tc, lo, hi = pm.find_theta_c(K_LIST, lo, hi, tol_deg=1e-3, verbose=True)

rows = []
print(" kappa/w0^2  theta_c(sim)  dossier  estimate(10)  diff   cubic-dimer sqrt(32k)")
for k, t, e in zip(K_LIST, tc, est):
    cub = np.degrees(np.sqrt(32 * k))
    d = DOSSIER.get(round(k, 4), np.nan)
    rows.append([k, t, d, e, 100 * (t - e) / t, cub])
    print(f" {k:8.4f}   {t:9.3f}   {d:6.1f}   {e:9.2f}   {100*(t-e)/t:5.1f}%   {cub:7.2f}")
np.savetxt(os.path.join(DATA, "threshold_vs_coupling.csv"), np.array(rows), delimiter=",",
           header="kappa_over_w0sq,theta_c_sim_deg,theta_c_dossier_deg,estimate_eq10_deg,"
                  "estimate_error_percent,cubic_dimer_sqrt32k_deg", comments="", fmt="%.5f")

# ---- figure (pass 2: theory curves added; formulas in threshold_theory.py) ----
import threshold_theory as tt
cur = tt.write_theory_curves()                 # also saves data/theory_thresholds.csv
kk = cur[:, 0]
# exact pitchfork of the full equations (Hill test of the in-phase mode), as theta_E
pf_amp = np.array([tt.exact_pitchfork_deg(k) for k in K_LIST])
pf_thE = pm.equivalent_amplitude_deg(2 * pm.W0**2 * (1 - np.cos(np.radians(pf_amp))))
np.savetxt(os.path.join(DATA, "pitchfork_vs_coupling.csv"), np.column_stack([K_LIST, pf_amp, pf_thE]),
           delimiter=",", fmt="%.6f", comments="",
           header="kappa_over_w0sq,inphase_amp_at_pitchfork_deg,thetaE_at_pitchfork_deg")

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.plot(kk, cur[:, 1], "-", color="tab:blue", lw=1.6,
        label=r"Manevitch–Romeo Eq. (14), $\epsilon=\kappa/(2\omega_0^2)$ (rescaled)")
ax.plot(kk, cur[:, 3], "-.", color="tab:green", lw=1.2,
        label=r"Kovaleva et al. Eq. (4.3), coupling $\beta[1-\cos(\theta_1-\theta_2)]$")
ax.plot(kk, cur[:, 7], "k:", lw=1, label=r"cubic dimer $\sqrt{32\kappa}/\omega_0$, eq. (4)")
ax.plot(kk, cur[:, 6], "--", color="tab:purple", lw=1.2,
        label=r"in-phase mode unstable, M&R (13) $\equiv$ Kovaleva (4.2), as $\theta_E$")
ax.plot(K_LIST, pf_thE, "s", mfc="none", color="tab:purple", ms=5,
        label=r"pitchfork, full equations (Hill test), as $\theta_E$")
ax.plot(K_LIST, tc, "o", color="tab:red", label=r"$\theta_c$, simulation (RK4)")
ax.set_xlabel(r"coupling $\kappa/\omega_0^2$")
ax.set_ylabel(r"angle (deg)")
ax.set_ylim(0, 125)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig2_threshold_map.png"), dpi=150)
print("pitchfork theta_E (Hill):", np.round(pf_thE, 3))
print("fig2 done")
