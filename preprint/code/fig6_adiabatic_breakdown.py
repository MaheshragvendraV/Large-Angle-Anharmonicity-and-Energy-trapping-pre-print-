"""
fig6_adiabatic_breakdown.py -- supplementary figure S3 (was Figure 6 in pass 2; renumbered in pass 3): when does the adiabatic picture fail?

Idea. The separatrix-crossing prediction assumes that friction changes Lambda SLOWLY compared
with the slow exchange motion. Friction lowers Lambda at the rate gamma; the slow motion runs
at about kappa/w0. Their ratio is the adiabatic parameter
        p = gamma / (kappa/w0) = w0^2 / (kappa Q) = 1 / (k Q),     k = kappa/w0^2.
If p is the only thing that matters, the release-angle ERROR (simulation minus prediction)
for all couplings should fall on ONE curve when plotted against p ("collapse"), but not when
plotted against Q.

Runs: k = 0.01, 0.025, 0.05, 0.075, 0.10;  10 values of Q from 100 to 6000;  start angle
1.186 theta_c(k) (as in Figure 4).
Phase averaging: the release angle scatters with the SLOW PHASE at the crossing (see
fig7_release_phase.py). To average this out without changing Q, each (k, Q) is run 8 times,
and in run j the friction is switched on only after an undamped delay t_on = j/8 of one slow
period P0. Without friction nothing is lost, so the delay only shifts the slow phase.
We report the mean over the 8 phases (the systematic error) and their standard deviation
(the phase scatter).

Collapse test (numbers in the summary): for each coupling we draw the curve error(log x),
interpolate all curves on a common grid where they overlap, and take the spread (standard
deviation across couplings) averaged over the grid. Done for x = p and for x = Q.
Small spread for p and large for Q = collapse.

Pass 5 (draft v3): the prediction is now the parameter-free energy label of the draft,
Lambda = E/(8 kappa) with E the total energy, closed-form areas (adiabatic_theory.predict_release_energy).
The old calibrated prediction (Lambda = 2E/E(theta_c,sim)) is only printed as a reference line in the
summary. The breakdown p (5 % below the Q = 6000 value) does not depend on which prediction is used,
because a per-coupling constant cancels in that difference; the collapse R^2 does.

Outputs: data/adiabatic_breakdown_runs.csv, data/adiabatic_breakdown_summary.txt,
         figures/figS3_adiabatic_breakdown.png
Run time: about 3 minutes.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm
from scipy.signal import find_peaks
from adiabatic_theory import predict_release_calibrated, predict_release_energy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
THETA_C = {round(r[0], 4): r[1] for r in tab}

K_LIST = [0.01, 0.025, 0.05, 0.075, 0.10]
Q_LIST = [100, 150, 220, 300, 450, 600, 1000, 1500, 3000, 6000]
N_PHASE = 8
RATIO = 90.0 / THETA_C[0.05]                 # start = 1.186 theta_c, as in Figure 4
h = pm.H_DEFAULT


def slow_period(start_deg, k_ratio):
    """Slow (hump-to-hump) period of the UNDAMPED trapped motion, one value per run."""
    t, Y = pm.run_history(start_deg, np.asarray(k_ratio) * pm.W0**2, 8 * pm.linear_swap_time(0.01), every=10)
    out = []
    for i in range(len(start_deg)):
        s2 = pm.share2(Y[:, :, i].T, k_ratio[i] * pm.W0**2)
        win = int(round(pm.T0 / 2 / (10 * h)))
        s2 = np.convolve(s2, np.ones(win) / win, mode="same")
        pk, _ = find_peaks(s2, distance=int(0.3 * pm.linear_swap_time(k_ratio[i]) / (10 * h)), prominence=0.005)
        out.append(np.mean(np.diff(t[pk])))
    return np.array(out)


def release_with_delay(start_deg, k_ratio, gamma, t_on, t_max=6000.0):
    """Damped runs (friction switched on at t_on). Returns t50 and theta_E at s2 = 50 %."""
    kappa = k_ratio * pm.W0**2
    y = pm.start_state(start_deg)
    E0 = sum(pm.energies(y, kappa))
    t50 = np.full(len(start_deg), np.nan)
    th50 = np.full(len(start_deg), np.nan)
    n = 0
    while True:
        n += 1
        t = n * h
        g = np.where(t >= t_on, gamma, 0.0)
        y = pm.rk4_step(y, h, kappa, g)
        E1, E2, Es = pm.energies(y, kappa)
        Et = E1 + E2 + Es
        new = np.isnan(t50) & (E2 / Et >= 0.5)
        t50 = np.where(new, t, t50)
        th50 = np.where(new, pm.equivalent_amplitude_deg(Et), th50)
        if np.all(~np.isnan(t50) | (Et < 1e-3 * E0)) or t >= t_max:
            return t50, th50


# ---------------------------------------------------------------- run everything at once
# (python fig6_adiabatic_breakdown.py --reuse  skips the 3-minute simulation and re-reads the CSV)
RUNS_CSV = os.path.join(DATA, "adiabatic_breakdown_runs.csv")
P0 = dict(zip(K_LIST, slow_period(np.array([RATIO * THETA_C[k] for k in K_LIST]), np.array(K_LIST))))
K, Q, J = np.meshgrid(K_LIST, Q_LIST, np.arange(N_PHASE), indexing="ij")
K, Q, J = K.ravel(), Q.ravel().astype(float), J.ravel()
start = np.array([RATIO * THETA_C[k] for k in K])
t_on = np.array([P0[k] for k in K]) * J / N_PHASE
if "--reuse" in sys.argv and os.path.exists(RUNS_CSV):
    old = np.loadtxt(RUNS_CSV, delimiter=",", skiprows=1)
    res = {"E_50": old[:, 6], "t50": old[:, 9]}
else:
    t50, th50 = release_with_delay(start, K, pm.W0 / Q, t_on)
    res = {"E_50": th50, "t50": t50 - t_on}

# ---------------------------------------------------------------- prediction for each coupling
pred = {k: predict_release_energy(RATIO * THETA_C[k], k)[0] for k in K_LIST}
pred_cal = {k: predict_release_calibrated(RATIO * THETA_C[k], THETA_C[k])[0] for k in K_LIST}   # reference only
th_pred = np.array([pred[k] for k in K])
err = res["E_50"] - th_pred                                   # error in degrees
# Error in ENERGY. The theory works with Lambda, which is proportional to the energy, so the
# natural error is the relative error of the release energy, in %:
#     errE = 100 ln( E_sim / E_pred ),   E = w0^2 (1 - cos theta_E)
# (Degrees mix in a coupling-dependent factor: 1 % of energy is 0.14 deg at 27 deg but 0.6 deg at 100 deg.)
errE = 100 * np.log((1 - np.cos(np.radians(res["E_50"]))) / (1 - np.cos(np.radians(th_pred))))
p = 1.0 / (K * Q)
np.savetxt(RUNS_CSV,
           np.column_stack([K, Q, J, t_on, start, p, res["E_50"], th_pred, err, res["t50"], errE]),
           delimiter=",", fmt="%.6g", comments="",
           header="kappa_over_w0sq,Q,phase_index,t_on_s,start_deg,p_adiabatic=w0^2/(kappa Q),theta_E50_sim_deg,"
                  "theta_pred_energy_label_deg,error_sim_minus_pred_deg,t_release_after_friction_on_s,"
                  "energy_error_percent=100ln(Esim/Epred)")

# mean and spread over the 8 slow phases for each (k, Q)
nK, nQ, nJ = len(K_LIST), len(Q_LIST), N_PHASE
D = err.reshape(nK, nQ, nJ)
mean, sd = np.nanmean(D, axis=2), np.nanstd(D, axis=2)          # degrees (NaN = never released)
EE = errE.reshape(nK, nQ, nJ)
meanE, sdE = np.nanmean(EE, axis=2), np.nanstd(EE, axis=2)      # energy, %
Pm = (1.0 / (np.array(K_LIST)[:, None] * np.array(Q_LIST)[None, :]))       # nominal p


def collapse_R2(x, values, degree=3):
    """Pool all couplings, fit ONE smooth curve (cubic polynomial in log10 x) through all points,
    and return R^2 = fraction of the variance explained. Same points for x = p and x = Q, so the
    two numbers can be compared directly: closer to 1 = better collapse onto one curve."""
    x, v = np.ravel(x), np.ravel(values)
    ok = np.isfinite(v)
    c = np.polyfit(np.log10(x[ok]), v[ok], degree)
    resid = v[ok] - np.polyval(c, np.log10(x[ok]))
    return 1 - resid.var() / v[ok].var()


lines = []
say = lambda s="": (print(s), lines.append(s))
say("start = 1.186 theta_c(k); p = w0^2/(kappa Q) = 1/(k Q); 8 slow phases per (k, Q)")
say("slow period P0 of the undamped start orbit (s): " + ", ".join(f"k={k}: {P0[k]:.1f}" for k in K_LIST))
say()
say("(1) error in DEGREES: simulated theta_E@50 - energy-label prediction (Lambda = E/(8 kappa)), mean +- sd over the 8 phases")
say("   k     theta_c  start   pred  | " + " ".join(f"Q={q:>5}" for q in Q_LIST))
for i, k in enumerate(K_LIST):
    say(f" {k:5.3f}  {THETA_C[k]:7.2f} {RATIO*THETA_C[k]:6.2f} {pred[k]:6.2f} | " +
        " ".join(f"{m:+5.1f}±{s:3.1f}".rjust(10) for m, s in zip(mean[i], sd[i])))
say()
say("(2) error in ENERGY (%): 100 ln(E_sim/E_pred), mean +- sd over the 8 phases")
for i, k in enumerate(K_LIST):
    say(f" {k:5.3f}                       | " +
        " ".join(f"{m:+5.1f}±{s:4.1f}".rjust(11) for m, s in zip(meanE[i], sdE[i])))
say()
say("   p for each cell:")
for i, k in enumerate(K_LIST):
    say(f" {k:5.3f}  p = " + " ".join(f"{x:7.4f}" for x in Pm[i]))
say()
Qm = np.broadcast_to(np.array(Q_LIST, float), Pm.shape)
say("COLLAPSE TEST: one smooth curve through all 50 (k, Q) points; R^2 = variance explained (1 = perfect collapse)")
for name, M, S in [("energy error ", meanE, sdE), ("degree error ", mean, sd)]:
    say(f"   {name} mean over phases : R^2 vs p = {collapse_R2(Pm, M):.3f}   vs Q = {collapse_R2(Qm, M):.3f}")
    say(f"   {name} phase scatter sd : R^2 vs p = {collapse_R2(Pm, S):.3f}   vs Q = {collapse_R2(Qm, S):.3f}")
say()
say("Breakdown: smallest p at which the mean energy error is more than 5 % below its Q = 6000 value")
for i, k in enumerate(K_LIST):
    bad = np.where(meanE[i] - meanE[i, -1] < -5.0)[0]
    pb = Pm[i][bad].min() if len(bad) else np.nan
    say(f"   k = {k:5.3f}: p_break = {pb:.4f}  (Q = {1/(k*pb) if np.isfinite(pb) else np.nan:.0f})")
fit = np.polyfit(np.log(Pm[np.isfinite(sdE)]), np.log(sdE[np.isfinite(sdE)]), 1)
say(f"Phase scatter vs p (all couplings, log-log fit): sd(%) = {np.exp(fit[1]):.0f} x p^{fit[0]:.2f}")
say(f"Slow-damping limit (Q = 6000) error by coupling (sim - energy label): " +
    ", ".join(f"k={k}: {mean[i,-1]:+.2f} deg ({meanE[i,-1]:+.1f} %)" for i, k in enumerate(K_LIST)))
say(f"Reference only, OLD calibrated prediction at Q = 6000 (sim - pred): " +
    ", ".join(f"k={k}: {np.nanmean(res['E_50'][(K == k) & (Q == 6000)]) - pred_cal[k]:+.1f} deg" for k in K_LIST))
with open(os.path.join(DATA, "adiabatic_breakdown_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
marks = "osD^v"
for i, k in enumerate(K_LIST):
    sel = K == k
    l, = ax[0].semilogx(Pm[i], meanE[i], marks[i] + "-", ms=5, label=fr"$\kappa={k}\,\omega_0^2$")
    ax[0].semilogx(p[sel], errE[sel], ".", color=l.get_color(), ms=2, alpha=0.5)
    ax[1].semilogx(Q_LIST, meanE[i], marks[i] + "-", ms=5, color=l.get_color())
    ax[1].semilogx(Q[sel], errE[sel], ".", color=l.get_color(), ms=2, alpha=0.5)
    ax[2].loglog(Pm[i], sdE[i], marks[i] + "-", ms=5, color=l.get_color())
for a in ax[:2]:
    a.axhline(0, color="k", lw=0.8)
ax[1].sharey(ax[0])
ax[0].set_ylim(-120, 25)
ax[0].text(0.02, 0.03, r"theory: $\Lambda=E/(8\kappa)$, eq. (13)", transform=ax[0].transAxes, fontsize=8)
ax[0].set_xlabel(r"adiabatic parameter $p=\omega_0^2/(\kappa Q)$")
ax[1].set_xlabel(r"quality factor $Q$")
ax[2].set_xlabel(r"adiabatic parameter $p=\omega_0^2/(\kappa Q)$")
ax[0].set_ylabel(r"release-energy error $100\,\ln(E_{\rm sim}/E_{\rm theory})$ (%)")
ax[2].set_ylabel("phase scatter: sd over 8 slow phases (%)")
ax[0].set_title("(a) mean of 8 phases, against p", fontsize=10)
ax[1].set_title("(b) the same against Q", fontsize=10)
ax[2].set_title("(c) phase scatter against p", fontsize=10)
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "figS3_adiabatic_breakdown.png"), dpi=150)
print("figS3 done")
