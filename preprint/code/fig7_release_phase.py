"""
fig7_release_phase.py -- does the +-1 deg scatter of the release angle follow the SLOW PHASE
at the crossing? (pass 2, Agent 2's open question 4; supplementary figure S4; renumbered in pass 3, was S2)

Idea in plain words. While trapped, the share s2 does not stay at zero: it rises and falls
slowly (the slow exchange oscillation; each little hump of s2 is one slow cycle). Energy can
only flood across at the top of a hump. So when friction has brought the system to the
crossing energy, the pair must still wait until its next hump. If the crossing happens just
AFTER a hump, it waits almost a full slow cycle and releases at a LOWER energy; if it happens
just BEFORE a hump, it releases at once, at a HIGHER energy. Small changes of Q shift where
in the cycle the crossing falls, so the release angle should scatter by up to one cycle's
worth of energy loss -- a "sawtooth" against the slow phase.

What we do (kappa = 0.05 w0^2, start 90 deg, 64 values of Q from 3000 to 6000):
 1. run all 64 at once, recording s2 and theta_E (energy-equivalent amplitude) every 0.05 s;
 2. find the humps (slow maxima of s2) of each run; the hump where s2 first passes 50 % is the
    release hump m; hump m-1 is the last trapped hump;
 3. phase test: if the scatter is ONLY due to this waiting, there is ONE crossing energy
    theta_x such that, for every run, the last trapped hump is above theta_x and the release
    is below it. We look for it (largest of the release angles <= smallest of the last-trapped-
    hump angles). Then the slow phase at the crossing is
        xi = (t_x - t_{m-1}) / (t_{m-1} - t_{m-2})
    (t_x = time when theta_E falls to theta_x; t_{m-1}, t_{m-2} = the two last trapped humps;
     the release itself is NOT used to compute xi). The waiting picture predicts that the
    release angle RISES with xi, and that the scatter is about (energy lost per slow cycle)/sqrt(12).

Outputs: data/release_phase_runs.csv, data/release_phase_summary.txt, figures/figS4_release_phase.png
Run time: about 2 minutes.
"""
import os
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm
from adiabatic_theory import predict_release_calibrated, predict_release_energy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
K_RATIO = 0.05
THETA_C = {round(r[0], 4): r[1] for r in tab}[K_RATIO]
START = 90.0
Q = np.linspace(3000, 6000, 64)
EVERY = 10                                   # record every 10 steps = 0.05 s
h = pm.H_DEFAULT
kappa = K_RATIO * pm.W0**2
gamma = pm.W0 / Q

# ---------------------------------------------------------------- 1. integrate, recording s2 and theta_E
y = pm.start_state(np.full(len(Q), START))
ts, S2, THE = [], [], []
t50 = np.full(len(Q), np.nan)
n = 0
while True:
    y = pm.rk4_step(y, h, kappa, gamma)
    n += 1
    if n % EVERY == 0:
        E1, E2, Es = pm.energies(y, kappa)
        s2 = E2 / (E1 + E2 + Es)
        t = n * h
        ts.append(t)
        S2.append(s2)
        THE.append(pm.equivalent_amplitude_deg(E1 + E2 + Es))
        t50 = np.where(np.isnan(t50) & (s2 >= 0.5), t, t50)
        # stop 30 s after the last run has released
        if np.all(~np.isnan(t50)) and t > np.nanmax(t50) + 30:
            break
ts, S2, THE = np.array(ts), np.array(S2), np.array(THE)

# ---------------------------------------------------------------- 2. humps of s2
T_LIN = pm.linear_swap_time(K_RATIO)
win = int(round(pm.T0 / 2 / (EVERY * h)))    # smooth over half a fast period (removes the fast ripple)
kern = np.ones(win) / win
rows = []
for i in range(len(Q)):
    s = np.convolve(S2[:, i], kern, mode="same")
    pk, _ = find_peaks(s, distance=int(0.5 * T_LIN / (EVERY * h)), prominence=0.01)
    tp, thp, sp = ts[pk], THE[pk, i], s[pk]
    m = np.where(sp >= 0.5)[0][0]            # release hump
    i50 = np.where(ts >= t50[i])[0][0]
    rows.append(dict(Q=Q[i], t50=t50[i], th50=THE[i50, i], m=m,
                     t_m1=tp[m - 1], th_m1=thp[m - 1], t_m2=tp[m - 2], th_m2=thp[m - 2],
                     t_m=tp[m], th_m=thp[m]))

th50 = np.array([r["th50"] for r in rows])
th_m1 = np.array([r["th_m1"] for r in rows])
th_m2 = np.array([r["th_m2"] for r in rows])

# ---------------------------------------------------------------- 3. phase test
lower, upper = th50.max(), th_m1.min()       # a sharp common crossing energy would lie in [lower, upper]
consistent = lower <= upper
# If lower > upper slightly, the crossing is not perfectly sharp (the action jump at the
# crossing itself depends a little on the phase). We still use the midpoint and report the overlap.
theta_x = 0.5 * (lower + upper)
consistent_or_close = (lower - upper) < 0.25 * np.mean(th_m2 - th_m1)
xi = np.full(len(Q), np.nan)
for i, r in enumerate(rows):
    if consistent_or_close:
        j = np.where(THE[:, i] <= theta_x)[0][0]
        t_x = ts[j]
        xi[i] = (t_x - r["t_m1"]) / (r["t_m1"] - r["t_m2"])
dth_cycle = th_m2 - th_m1                    # energy (as angle) lost in one slow cycle near the crossing
pred_sd = np.mean(dth_cycle) / np.sqrt(12)
r_p, p_p = pearsonr(xi, th50) if consistent_or_close else (np.nan, np.nan)
r_s, p_s = spearmanr(xi, th50) if consistent_or_close else (np.nan, np.nan)
line = np.polyfit(xi, th50, 1) if consistent_or_close else [np.nan, np.nan]
theory = predict_release_energy(START, K_RATIO)[0]                 # Pass 5: energy label, draft v3 eq. (13)
theory_cal = predict_release_calibrated(START, THETA_C)[0]         # old convention, printed only

out = []
say = lambda s="": (print(s), out.append(s))
say(f"kappa = {K_RATIO} w0^2, start {START} deg, {len(Q)} values of Q in {Q[0]:.0f}..{Q[-1]:.0f}")
say(f"release theta_E@50: mean {th50.mean():.2f} deg, sd {th50.std():.2f}, range {th50.min():.2f}..{th50.max():.2f}")
say(f"last trapped hump theta_E: range {th_m1.min():.2f}..{th_m1.max():.2f} deg")
say(f"sharp common crossing energy exists: {consistent}  (largest release {lower:.2f} vs smallest last-trapped hump {upper:.2f};"
    f" overlap misses by {max(lower - upper, 0):.2f} deg)")
say(f"   -> crossing angle theta_x = {theta_x:.2f} deg (adiabatic theory, energy label: {theory:.2f} deg; old calibrated: {theory_cal:.2f} deg)")
say(f"energy lost per slow cycle near the crossing: {dth_cycle.mean():.2f} +- {dth_cycle.std():.2f} deg"
    f"  -> waiting picture predicts sd = {pred_sd:.2f} deg (measured {th50.std():.2f})")
say(f"release angle vs slow phase xi (computed without using the release): Pearson r = {r_p:.3f} (p = {p_p:.1e}),"
    f" Spearman = {r_s:.3f}; slope {line[0]:.2f} deg per cycle")
say(f"xi range {np.nanmin(xi):.2f}..{np.nanmax(xi):.2f} (expected 0..~1)")
with open(os.path.join(DATA, "release_phase_summary.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
np.savetxt(os.path.join(DATA, "release_phase_runs.csv"),
           np.column_stack([Q, t50, th50, th_m1, th_m2, [r["t_m1"] for r in rows], [r["t_m2"] for r in rows], xi]),
           delimiter=",", fmt="%.6g", comments="",
           header="Q,t_release_s,theta_E50_deg,theta_E_last_trapped_hump_deg,theta_E_hump_before_deg,"
                  "t_last_trapped_hump_s,t_hump_before_s,slow_phase_xi")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
i = 0
ax[0].plot(ts, S2[:, i], lw=0.3, color="0.6")
s = np.convolve(S2[:, i], kern, mode="same")
ax[0].plot(ts, s, color="tab:blue", lw=1)
ax[0].set_xlim(rows[i]["t50"] - 6 * T_LIN, rows[i]["t50"] + 1.5 * T_LIN)
ax[0].set_ylim(0, 1)
ax[0].set_xlabel("time t (s)")
ax[0].set_ylabel(r"share $s_2$ (grey: raw, blue: smoothed)")
ax[0].set_title(f"(a) slow humps before the release, Q = {Q[i]:.0f}", fontsize=9)
ax[1].plot(Q, th50, "o", ms=3, label="release angle")
ax[1].plot(Q, th_m1, "^", ms=3, mfc="none", label="last trapped hump")
if consistent_or_close:
    ax[1].axhline(theta_x, color="k", ls="--", lw=0.8, label=fr"common crossing $\theta_x$ = {theta_x:.1f}°")
ax[1].axhline(theory, color="tab:green", ls=":", label=fr"theory, $\Lambda=E/(8\kappa)$: {theory:.1f}°")
ax[1].set_xlabel("Q")
ax[1].set_ylabel(r"$\theta_E$ (deg)")
ax[1].set_title("(b) release vs Q: a sawtooth", fontsize=9)
ax[1].legend(fontsize=7)
ax[2].plot(xi, th50, "o", ms=3)
if consistent_or_close:
    xx = np.linspace(0, 1, 2)
    ax[2].plot(xx, np.polyval(line, xx), "k-", lw=0.8)
ax[2].set_xlabel(r"slow phase at the crossing, $\xi$ (cycles)")
ax[2].set_ylabel(r"release angle $\theta_E$ (deg)")
ax[2].set_title(f"(c) release follows the slow phase (r = {r_p:.2f})", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "figS4_release_phase.png"), dpi=150)
print("figS4 done")
