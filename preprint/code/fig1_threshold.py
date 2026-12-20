"""
fig1_threshold.py -- Figure 1: energy exchange and the self-trapping threshold (kappa = 0.05 w0^2).

Reproduces dossier Fig. 6/7, Table 2 (largest share vs start angle), theta_c = 75.9 deg
and Table 3 (swap times near theta_c).

Outputs:
  data/beats_5deg.csv                 t, s2 for a 5 deg start (90 s)
  data/share_time_series.csv          t, s2 for 30, 75, 90 deg starts (164 s)
  data/max_transfer_vs_angle.csv      start angle, largest s2 within 8 linear swap times
  data/threshold_kappa005.txt         theta_c and its sensitivity checks
  data/swap_times_table3.csv          swap times at 5, 75, 75.5, 75.7, 75.75 deg
  figures/fig1_threshold.png
Run time: about 1 minute.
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
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

K_RATIO = 0.05                     # kappa / w0^2
KAPPA = K_RATIO * pm.W0**2
T_LIN = pm.linear_swap_time(K_RATIO)
WINDOW = 8 * T_LIN                 # dossier: largest s2 over 8 linear swap times (164 s)

# ---------- (a) time series of the share s2(t) ----------
t5, Y5 = pm.run_history([5.0], KAPPA, 90.0, every=4)
s5 = pm.share2(Y5[:, :, 0].T, KAPPA)
np.savetxt(os.path.join(DATA, "beats_5deg.csv"), np.column_stack([t5, s5]),
           delimiter=",", header="t_s,s2", comments="")

starts = [30.0, 75.0, 90.0]
t, Y = pm.run_history(starts, KAPPA, WINDOW, every=4)
s_series = pm.share2(np.moveaxis(Y, 0, 1), KAPPA)            # shape (times, 3)
np.savetxt(os.path.join(DATA, "share_time_series.csv"), np.column_stack([t, s_series]),
           delimiter=",", header="t_s,s2_30deg,s2_75deg,s2_90deg", comments="")

# ---------- (b) largest share vs start angle ----------
angles = np.unique(np.concatenate([np.arange(5.0, 150.5, 1.0), np.arange(74.0, 78.01, 0.1)]))
best, t_best = pm.max_share(angles, KAPPA, WINDOW)
np.savetxt(os.path.join(DATA, "max_transfer_vs_angle.csv"), np.column_stack([angles, best, t_best]),
           delimiter=",", header="start_deg,max_s2,time_of_max_s", comments="", fmt="%.6f")

# ---------- theta_c and how sensitive it is to the definition ----------
lines = []
tc, lo, hi = pm.find_theta_c([K_RATIO], [75.0], [76.0], cutoff=0.5, tol_deg=1e-4)
lines.append(f"theta_c (cutoff 50%, window 8 swaps, h = T0/400) = {tc[0]:.4f} deg  [dossier: 75.9]")
for cut in [0.3, 0.75, 0.9]:
    # a cutoff of 30% sits below the trapped-side maximum (~46% at 76 deg) -> different meaning
    lo_b = 75.0
    hi_b = 76.0 if cut > 0.47 else 90.0
    tcc = pm.find_theta_c([K_RATIO], [lo_b], [hi_b], cutoff=cut, tol_deg=1e-4)[0][0]
    lines.append(f"   cutoff {cut:.0%}: theta_c = {tcc:.4f} deg")
tcw = pm.find_theta_c([K_RATIO], [75.0], [76.0], window_swaps=4, tol_deg=1e-4)[0][0]
lines.append(f"   window 4 swaps instead of 8: theta_c = {tcw:.4f} deg")
tch = pm.find_theta_c([K_RATIO], [75.0], [76.0], tol_deg=1e-4, h=pm.T0 / 800)[0][0]
lines.append(f"   step T0/800 instead of T0/400: theta_c = {tch:.4f} deg")
lines.append(f"estimate eq.(10) sqrt(32 (w2-w1)/w0) = {pm.estimate_theta_c_deg(K_RATIO):.2f} deg")
lines.append(f"averaged (cubic) dimer threshold sqrt(32 kappa)/w0 = "
             f"{np.degrees(np.sqrt(32 * K_RATIO)):.2f} deg")
for a in [5, 75, 76, 80, 90, 120]:
    lines.append(f"   start {a:3d} deg: largest share to pendulum 2 = {100*best[np.isclose(angles, a)][0]:.2f} %")

# ---------- Table 3: swap times ----------
t3_angles = np.array([5.0, 75.0, 75.5, 75.7, 75.75])
T50, T90, Tmax = pm.swap_times(t3_angles, KAPPA, 200.0)
np.savetxt(os.path.join(DATA, "swap_times_table3.csv"), np.column_stack([t3_angles, T50, T90, Tmax]),
           delimiter=",", header="start_deg,T50_s,T90_s,Tmax_s", comments="", fmt="%.4f")
for a, x50, x90, xm in zip(t3_angles, T50, T90, Tmax):
    lines.append(f"   start {a:6.2f} deg: first full swap Tmax = {xm:.2f} s (T50 = {x50:.2f} s, T90 = {x90:.2f} s)")
with open(os.path.join(DATA, "threshold_kappa005.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------- figure ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
colors = ["tab:blue", "tab:orange", "tab:red"]
for j, a in enumerate(starts):
    ax[0].plot(t, s_series[:, j], color=colors[j], lw=0.6, label=f"start {a:.0f}°")
ax[0].set_xlabel("time t (s)")
ax[0].set_ylabel(r"energy share of pendulum 2, $s_2$")
ax[0].set_xlim(0, WINDOW)
ax[0].set_ylim(0, 1.02)
ax[0].legend(loc="upper right", fontsize=8)
ax[0].set_title(r"(a) $\kappa = 0.05\,\omega_0^2$")

ax[1].plot(angles, 100 * best, "k.-", ms=3, lw=0.8, label="simulation (RK4)")
ax[1].axvline(tc[0], color="tab:red", ls="--", label=fr"$\theta_c$ = {tc[0]:.2f}°")
ax[1].axvline(pm.estimate_theta_c_deg(K_RATIO), color="tab:gray", ls=":",
              label=f"estimate (10) = {pm.estimate_theta_c_deg(K_RATIO):.1f}°")
ax[1].set_xlabel(r"start angle of pendulum 1, $\theta_0$ (deg)")
ax[1].set_ylabel(r"largest share reaching pendulum 2 (%)")
ax[1].set_title("(b) threshold (window: 8 linear swap times)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig1_threshold.png"), dpi=150)
print("fig1 done")
