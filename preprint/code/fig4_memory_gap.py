"""
fig4_memory_gap.py -- Figure 4: the memory gap (to-do item A).

Light damping -gamma*theta_i' is added to both pendulums, Q = w0/gamma.
A pair released ABOVE theta_c stays trapped while friction slowly drains the energy,
and only "opens" (sends its energy to pendulum 2) at a lower amplitude: the release angle.

Definitions of the release angle (all recorded, to test sensitivity). The "moment of
release" is when s2 first exceeds 50 % (dossier). What angle to quote at that moment:
  E@50   : MAIN. Energy-equivalent amplitude of the TOTAL energy at that moment,
           theta_E = arccos(1 - E/w0^2): the swing pendulum 1 would have if it still held
           all the energy. Does not depend on any time window.
  W2@50  : pendulum 1's largest |theta1| in the last 2 linear swap times before the moment
           (= 41 s at kappa = 0.05; this reproduces the dossier's Table 5 numbers, which
           were evidently taken over a ~40 s window)
  W1@50  : the same with a window of 1 linear swap time
  A1@50  : pendulum 1's largest of its last two turning points (its swing AT the moment).
           By then it has already given away half its energy, so this is much lower.
  E@40, E@60 : like E@50 but with the moment defined by s2 = 40 % or 60 % (sensitivity of
           the "moment" itself)

Run sets
  1. dossier Table 5: kappa = 0.05, start 90 deg, gamma = 0.0005 ... 0.01 s^-1
  2. MAP: kappa/w0^2 = 0.01, 0.025, 0.05, 0.075, 0.10  x  Q = 6000, 3000, 1500, 600, 300, 150,
     start angle = 1.186 theta_c(kappa)  (same ratio as 90 deg / 75.9 deg)
  3. start-angle test (kappa = 0.05): start 80 ... 120 deg, Q = 6000 and 1500
  4. step check: set 1 again with h = T0/800

Outputs: data/memory_gap_runs.csv (every run, every definition), data/friction_90deg_Q3132.csv,
         data/memory_gap_summary.txt, figures/fig4_memory_gap.png
Run time: about 4 minutes.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm
from fig4_helpers import damped_release

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")

# theta_c(kappa) from fig2 (run fig2_threshold_map.py first)
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
THETA_C = {round(r[0], 4): r[1] for r in tab}


# ------------------------------------------------------------------ build the run list
runs = []          # (set, start, k_ratio, gamma)
for g in [0.0005, 0.001, 0.002, 0.005, 0.01]:
    runs.append((1, 90.0, 0.05, g))
Q_LIST = [6000, 3000, 1500, 600, 300, 150]
K_MAP = [0.01, 0.025, 0.05, 0.075, 0.10]
RATIO = 90.0 / THETA_C[0.05]
for k in K_MAP:
    for Q in Q_LIST:
        runs.append((2, RATIO * THETA_C[k], k, pm.W0 / Q))
for a in [80.0, 85.0, 90.0, 100.0, 110.0, 120.0]:
    for Q in [6000, 1500]:
        runs.append((3, a, 0.05, pm.W0 / Q))
runs = np.array(runs)

res = damped_release(runs[:, 1], runs[:, 2], runs[:, 3])
# step check (set 1 with half the step)
s1 = runs[:, 0] == 1
res_h2 = damped_release(runs[s1, 1], runs[s1, 2], runs[s1, 3], h=pm.T0 / 800)

cols = ["t50", "E_50", "W2_50", "W1_50", "A1_50", "t40", "E_40", "t60", "E_60"]
table = np.column_stack([runs, pm.W0 / runs[:, 3], [THETA_C[round(k, 4)] for k in runs[:, 2]]]
                        + [res[c] for c in cols])
np.savetxt(os.path.join(DATA, "memory_gap_runs.csv"), table, delimiter=",", fmt="%.6g",
           header="set,start_deg,kappa_over_w0sq,gamma_per_s,Q,theta_c_deg," + ",".join(cols), comments="")

# ------------------------------------------------------------------ summary text
L = []
L.append("SET 1  dossier Table 5 (kappa = 0.05, start 90 deg)   [dossier values in brackets]")
dossier5 = {0.0005: (1349, 61.4), 0.001: (650, 63.1), 0.002: (335, 63.2), 0.005: (155, 61.3), 0.01: (72, 70.3)}
for i in np.where(s1)[0]:
    g = runs[i, 3]
    j = list(np.where(s1)[0]).index(i)
    L.append(f"  gamma {g:.4f} (Q {pm.W0/g:5.0f}): opens t = {res['t50'][i]:7.1f} s [{dossier5[g][0]}], "
             f"W2@50 = {res['W2_50'][i]:.1f} deg [{dossier5[g][1]}], W1@50 = {res['W1_50'][i]:.1f}, "
             f"A1@50 = {res['A1_50'][i]:.1f}, E@50 = {res['E_50'][i]:.1f}, E@40 = {res['E_40'][i]:.1f}, "
             f"E@60 = {res['E_60'][i]:.1f} | h/2: t = {res_h2['t50'][j]:.1f} s, E@50 = {res_h2['E_50'][j]:.2f}, "
             f"W2@50 = {res_h2['W2_50'][j]:.2f}")
L.append("")
L.append("SET 2  MAP: release angle E@50 (deg) [W2@50 in brackets]")
L.append("  kappa  theta_c  start  | " + " | ".join(f"Q={Q:5d}" for Q in Q_LIST))
for k in K_MAP:
    sel = (runs[:, 0] == 2) & np.isclose(runs[:, 2], k)
    cells = [f"{e:5.1f} [{a:5.1f}]" for a, e in zip(res["W2_50"][sel], res["E_50"][sel])]
    L.append(f"  {k:5.3f}  {THETA_C[k]:6.2f}  {runs[sel, 1][0]:6.2f} | " + " | ".join(cells))
L.append("  release angle / theta_c (E@50):")
for k in K_MAP:
    sel = (runs[:, 0] == 2) & np.isclose(runs[:, 2], k)
    L.append(f"  {k:5.3f}: " + "  ".join(f"{x:.3f}" for x in res["E_50"][sel] / THETA_C[k])
             + f"   gap theta_c - E@50 (deg): " + " ".join(f"{THETA_C[k]-x:.1f}" for x in res["E_50"][sel]))
L.append("")
L.append("SET 3  start-angle test, kappa = 0.05: E@50 [W2@50]")
for a in [80.0, 85.0, 90.0, 100.0, 110.0, 120.0]:
    sel = (runs[:, 0] == 3) & np.isclose(runs[:, 1], a)
    L.append(f"  start {a:5.1f}: Q=6000 {res['E_50'][sel][0]:5.1f} [{res['W2_50'][sel][0]:5.1f}]   "
             f"Q=1500 {res['E_50'][sel][1]:5.1f} [{res['W2_50'][sel][1]:5.1f}]")
L.append("")
light = (runs[:, 0] == 2) & (pm.W0 / runs[:, 3] >= 600)
spread = []
for c in ["E_50", "E_40", "E_60", "W2_50", "W1_50", "A1_50"]:
    r = res[c][light] / np.array([THETA_C[round(k, 4)] for k in runs[light, 2]])
    spread.append(f"{c}: {r.min():.3f}-{r.max():.3f}")
L.append("Definition sensitivity, light damping (Q >= 600), release/theta_c over all kappa:  " + ";  ".join(spread))
with open(os.path.join(DATA, "memory_gap_summary.txt"), "w") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))

# ------------------------------------------------------------------ example time series
t, Y = pm.run_history([90.0], 0.05 * pm.W0**2, 900.0, gamma=0.001, every=20)
s2 = pm.share2(Y[:, :, 0].T, 0.05 * pm.W0**2)
np.savetxt(os.path.join(DATA, "friction_90deg_Q3132.csv"), np.column_stack([t, np.degrees(Y[:, 0, 0]),
           np.degrees(Y[:, 1, 0]), s2]), delimiter=",", header="t_s,theta1_deg,theta2_deg,s2",
           comments="", fmt="%.6g")

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].plot(t, np.degrees(Y[:, 0, 0]), lw=0.3, color="tab:blue", label=r"$\theta_1$")
ax[0].plot(t, np.degrees(Y[:, 1, 0]), lw=0.3, color="tab:red", alpha=0.7, label=r"$\theta_2$")
ax[0].axhline(THETA_C[0.05], color="k", ls="--", lw=0.8)
ax[0].axhline(-THETA_C[0.05], color="k", ls="--", lw=0.8)
ax[0].text(t[-1], THETA_C[0.05] + 3, r"$\pm\theta_c$", fontsize=8, ha="right")  # pass 3: right end, clear of the trace
i_ex = np.where(s1 & np.isclose(runs[:, 3], 0.001))[0][0]
ax[0].axvline(res["t50"][i_ex], color="gray", ls=":")
ax[0].set_xlabel("time t (s)")
ax[0].set_ylabel("angle (deg)")
ax[0].set_title(r"(a) $\kappa=0.05\,\omega_0^2$, start 90°, $Q=3132$")
ax[0].set_ylim(-100, 115)
ax[0].legend(loc="upper right", fontsize=8, ncol=2)  # pass 3: legend moved off the trace

mk = ["o", "s", "^", "D", "v"]
for m, k in zip(mk, K_MAP):
    sel = (runs[:, 0] == 2) & np.isclose(runs[:, 2], k)
    Q = pm.W0 / runs[sel, 3]
    l, = ax[1].semilogx(Q, res["E_50"][sel], m + "-", ms=5, label=fr"$\kappa={k}$ ($\theta_c$={THETA_C[k]:.1f}°)")
    ax[1].axhline(THETA_C[k], color=l.get_color(), ls="--", lw=0.8)
    ax[2].semilogx(Q, res["E_50"][sel] / THETA_C[k], m + "-", color=l.get_color(), ms=5, label=fr"$\kappa={k}$")
    ax[2].semilogx(Q, res["W2_50"][sel] / THETA_C[k], m + ":", color=l.get_color(), ms=3, mfc="none")
ax[1].set_xlabel(r"quality factor $Q=\omega_0/\gamma$")
ax[1].set_ylabel(r"release angle $\theta_E$ at $s_2=50\%$ (deg)")
ax[1].set_title(r"(b) memory-gap map (dashed: $\theta_c$); start $1.186\,\theta_c$")
ax[1].legend(fontsize=7, loc="upper right")
ax[2].axhline(1.0, color="k", lw=0.8)
ax[2].set_xlabel(r"quality factor $Q=\omega_0/\gamma$")
ax[2].set_ylabel(r"release angle / $\theta_c$")
ax[2].set_title(r"(c) scaled; solid: $\theta_E$@50, dotted: max $|\theta_1|$ in last $2T_{\rm lin}$", fontsize=9)
ax[2].legend(fontsize=7)
for a_ in ax[1:]:
    a_.set_xticks(Q_LIST)
    a_.set_xticklabels([str(q) for q in Q_LIST], fontsize=7)
    a_.minorticks_off()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig4_memory_gap.png"), dpi=150)
print("fig4 done")
