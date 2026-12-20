"""
fig5_trapped_orbit.py -- Figure 5: why does the trap open where it does? (to-do item C, first attempt)

Three pieces, kappa = 0.05 w0^2 unless stated:

 (1) The trapped periodic orbit of the UNDAMPED system ("localised nonlinear normal mode"):
     both pendulums at rest at t = 0 (theta1 = a, theta2 = b), and again at rest at t = T/2.
     Unknowns (b, T) for each a are found by SHOOTING + NEWTON (solve_ivp DOP853).
     We follow the family as a decreases and check its stability (Floquet multipliers).
     It ends where it merges with the in-phase mode (theta1 = theta2): a pitchfork.
     The merging point is cross-checked with a Hill-equation stability test of the in-phase mode.

 (2) Adiabatic theory of the release (averaged "dimer" equations, see 04-code-check.md):
     slow variables z = (E1 - E2)/(E1 + E2) and phase difference phi,
         H(z, phi) = (Lambda/2) z^2 + sqrt(1 - z^2) cos(phi),   Lambda proportional to energy.
     Trapping from rest happens for Lambda > 2 (that is theta_c). The trapped orbit encloses
     an area in the (phi, z) plane that stays CONSTANT while friction slowly lowers Lambda
     (an adiabatic invariant). The trap opens when the separatrix lobe has shrunk to that
     area. The trapped stationary state itself vanishes only later, at Lambda = 1.
     Pass 5 (draft v3): the figure uses ONE convention, the parameter-free energy label
         Lambda = E / (8 kappa),  E = total energy (spring included)      (draft eq. 9)
     with the closed-form areas I0 = pi - 2E(2/Lambda0), S = 2(alpha - sin alpha) (draft eq. 13).
     The old conversions 'pure' (Lambda = w0^2 theta^2 / (16 kappa)) and 'calibrated'
     (Lambda = 2 E / E(theta_c), SIMULATED theta_c) are still written to adiabatic_prediction.csv
     (check_draft_numbers.py reads them) but are no longer plotted.

 (3) Test against the full damped simulation: release angle theta_E@50 vs START angle
     (80 ... 120 deg), 8 values of Q between 3000 and 6000 each, to measure the scatter.

Panel (c) also reads data/offset_startscan_runs.csv (Q = 48000 start scan, written by offset_theory.py).
If that file is missing (fresh checkout), panel (c) shows only the Q = 3000-6000 runs of part (3);
re-run this script after offset_theory.py.

Outputs: data/trapped_orbit_branch.csv, data/inphase_hill.csv, data/adiabatic_prediction.csv,
         data/release_vs_start.csv, data/trapped_orbit_summary.txt, figures/fig5_trapped_orbit.png
Run time: about 4 minutes.
"""
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm
from fig4_helpers import damped_release

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
K_RATIO = 0.05
KAPPA = K_RATIO * pm.W0**2
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
THETA_C = {round(r[0], 4): r[1] for r in tab}[K_RATIO]
TOL = dict(method="DOP853", rtol=1e-11, atol=1e-12)
summary = []


def flow(y0, t_end):
    """Undamped flow map: state after time t_end starting from y0 (length-4 array)."""
    f = lambda t, y: pm.rhs(y.reshape(4, 1), KAPPA).ravel()
    return solve_ivp(f, (0, t_end), y0, **TOL).y[:, -1]


# ============================================================ (1) shooting + Newton
def residual(a, b, T):
    """Both velocities at T/2 must vanish (time-symmetric periodic orbit)."""
    y = flow(np.array([a, b, 0.0, 0.0]), T / 2)
    return np.array([y[2], y[3]])


def newton(a, b, T, max_iter=30):
    for it in range(max_iter):
        r = residual(a, b, T)
        if np.max(np.abs(r)) < 1e-10:
            return b, T, True
        eps = 1e-7
        J = np.column_stack([(residual(a, b + eps, T) - r) / eps,
                             (residual(a, b, T + eps) - r) / eps])
        db, dT = np.linalg.solve(J, -r)
        step = min(1.0, 0.05 / max(abs(db), 1e-12))          # never move b by more than 0.05 rad
        b, T = b + step * db, T + step * dT
    return b, T, False


def floquet(a, b, T):
    """Largest |Floquet multiplier| of the periodic orbit (monodromy matrix by finite differences)."""
    y0 = np.array([a, b, 0.0, 0.0])
    yT = flow(y0, T)
    M = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = 1e-7
        M[:, j] = (flow(y0 + e, T) - yT) / 1e-7
    mu = np.linalg.eigvals(M)
    # Two multipliers are always 1 (shift along the orbit, change of energy); they form a
    # Jordan block, so finite differences put them only ~sqrt(1e-7) ~ 1e-3 away from 1.
    # Stability is decided by the OTHER pair: drop the two closest to 1.
    nontrivial = mu[np.argsort(np.abs(mu - 1))[2:]]
    return np.max(np.abs(nontrivial)), np.max(np.abs(yT - y0))


def single_period(a):
    from scipy.special import ellipk
    return 4 * ellipk(np.sin(a / 2) ** 2) / pm.W0

branch = []
a = np.radians(120.0)
Om = 2 * np.pi / single_period(a)
T = 2 * np.pi / np.sqrt(Om**2 + KAPPA)
b = KAPPA * a / (pm.W0**2 + KAPPA - (2 * np.pi / T) ** 2)       # linear forced-response guess
da = np.radians(1.0)
prev = None
while a > np.radians(20):
    b_new, T_new, ok = newton(a, b, T)
    if not ok or b_new / a > 0.999:
        if da > np.radians(0.02):                 # retry with a smaller step near the end
            a += da
            da /= 4
            a -= da
            if prev is not None:
                b, T = prev[1], prev[2]
            continue
        break
    b, T = b_new, T_new
    mu_max, closure = floquet(a, b, T)
    E = sum(pm.energies(np.array([[a], [b], [0.0], [0.0]]), KAPPA))[0]
    E1 = pm.W0**2 * (1 - np.cos(a))
    E2 = pm.W0**2 * (1 - np.cos(b))
    branch.append([np.degrees(a), np.degrees(b), T, pm.equivalent_amplitude_deg(E), E1 / (E1 + E2),
                   mu_max, closure])
    # linear extrapolation as the next guess
    if prev is not None:
        slope_b = (b - prev[1]) / (a - prev[0])
        slope_T = (T - prev[2]) / (a - prev[0])
    else:
        slope_b, slope_T = 0.0, 0.0
    prev = (a, b, T)
    a -= da
    b, T = b - slope_b * da, T - slope_T * da
branch = np.array(branch)
np.savetxt(os.path.join(DATA, "trapped_orbit_branch.csv"), branch, delimiter=",", fmt="%.8g",
           header="a_theta1_deg,b_theta2_deg,period_s,theta_E_deg,share_pendulum1,max_floquet_abs,closure_error",
           comments="")
summary.append(f"(1) localised periodic orbit followed from a = 120 deg down to a = {branch[-1,0]:.3f} deg "
               f"(b = {branch[-1,1]:.3f} deg, theta_E = {branch[-1,3]:.2f} deg), {len(branch)} orbits")
summary.append(f"    largest |non-trivial Floquet multiplier| along the branch: {branch[:,5].max():.6f} "
               f"(1 = stable, on the unit circle); worst closure error {branch[:,6].max():.1e}")

# in-phase mode: theta1 = theta2 = Theta(t) (a single pendulum, spring never stretched).
# antisymmetric perturbation u = theta1 - theta2 obeys  u'' = -(w0^2 cos Theta + 2 kappa) u.
def hill_trace(a):
    T = single_period(a)
    def f(t, y):
        Th, Thd, u1, u1d, u2, u2d = y
        k = pm.W0**2 * np.cos(Th) + 2 * KAPPA
        return [Thd, -pm.W0**2 * np.sin(Th), u1d, -k * u1, u2d, -k * u2]
    y = solve_ivp(f, (0, T), [a, 0, 1, 0, 0, 1], **TOL).y[:, -1]
    return y[2] + y[5]                       # trace of the 2x2 monodromy matrix

amps = np.radians(np.arange(20.0, 70.01, 1.0))
traces = np.array([hill_trace(x) for x in amps])
np.savetxt(os.path.join(DATA, "inphase_hill.csv"), np.column_stack([np.degrees(amps), traces]),
           delimiter=",", header="inphase_amplitude_deg,monodromy_trace(stable if |trace|<2)", comments="")
j = np.where(np.diff(np.sign(traces - 2)))[0][0]
a_bif = brentq(lambda x: hill_trace(x) - 2, amps[j], amps[j + 1], xtol=1e-12)
E_bif = 2 * pm.W0**2 * (1 - np.cos(a_bif))
thE_bif = pm.equivalent_amplitude_deg(E_bif)
summary.append(f"    in-phase mode loses stability (trace = 2) at amplitude {np.degrees(a_bif):.3f} deg "
               f"-> total-energy amplitude theta_E = {thE_bif:.2f} deg: the trapped orbit is born/vanishes here")

# ============================================================ (2) adiabatic theory
# (the area functions live in adiabatic_theory.py, shared with fig6 and fig7)
from adiabatic_theory import release_Lambda, lobe_area_closed, predict_release_energy

starts = np.array([78.0, 80, 85, 90, 95, 100, 110, 120])
Ec = pm.W0**2 * (1 - np.cos(np.radians(THETA_C)))
pred = []
for s in starts:
    Es0 = pm.W0**2 * (1 - np.cos(np.radians(s)))
    # calibrated: Lambda = 2 E / E(theta_c)
    L0c = 2 * Es0 / Ec
    Lrc, A0c = release_Lambda(L0c)
    th_cal = pm.equivalent_amplitude_deg(Ec * Lrc / 2)
    # pure cubic: Lambda = w0^2 theta^2 / (16 kappa), theta = energy-equivalent amplitude in rad
    L0p = np.radians(s) ** 2 / (16 * K_RATIO)
    Lrp, A0p = release_Lambda(L0p)
    th_pure = np.degrees(np.radians(s) * np.sqrt(Lrp / L0p))
    # energy label (draft v3, the only one plotted): Lambda = E_total / (8 kappa), closed-form areas
    th_en, L0e, A0e, Lre = predict_release_energy(s, K_RATIO)
    pred.append([s, L0c, A0c, Lrc, th_cal, L0p, Lrp, th_pure, L0e, A0e, Lre, th_en])
pred = np.array(pred)
np.savetxt(os.path.join(DATA, "adiabatic_prediction.csv"), pred, delimiter=",", fmt="%.6g",
           header="start_deg,Lambda0_cal,area0_cal,Lambda_release_cal,theta_release_cal_deg,"
                  "Lambda0_pure,Lambda_release_pure,theta_release_pure_deg,"
                  "Lambda0_energy,area0_energy,Lambda_release_energy,theta_release_energy_deg", comments="")
th_bif_en = np.degrees(np.arccos(1 - 8 * K_RATIO))           # Lambda = 1 <=> E = 8 kappa (exact pitchfork)
i90 = np.where(starts == 90)[0][0]
summary.append(f"(2) adiabatic separatrix-crossing prediction for a 90 deg start, energy label Lambda = E/(8 kappa): "
               f"Lambda0 = {pred[i90, 8]:.4f}, I0 = {pred[i90, 9]:.4f}, Lambda_r = {pred[i90, 10]:.4f}, "
               f"release at theta_E = {pred[i90, 11]:.2f} deg")
summary.append(f"    (old conventions, not plotted: calibrated {pred[i90, 4]:.1f} deg, pure cubic {pred[i90, 7]:.1f} deg)")
summary.append(f"    averaged-theory point where the trapped state vanishes (Lambda = 1, E = 8 kappa): "
               f"{th_bif_en:.2f} deg; full system (Hill test): {thE_bif:.2f} deg")

# ============================================================ (3) full simulation vs start angle
Qs = np.linspace(3000, 6000, 8)
S, QQ = np.meshgrid(starts, Qs, indexing="ij")
res = damped_release(S.ravel(), np.full(S.size, K_RATIO), pm.W0 / QQ.ravel())
rel = res["E_50"].reshape(S.shape)
np.savetxt(os.path.join(DATA, "release_vs_start.csv"),
           np.column_stack([S.ravel(), QQ.ravel(), res["E_50"], res["W2_50"], res["t50"]]),
           delimiter=",", header="start_deg,Q,theta_E_at_s2_50_deg,maxtheta1_last2Tlin_deg,t_open_s",
           comments="", fmt="%.6g")
summary.append("(3) full damped simulation, release theta_E@50 (mean +- std over 8 Q in 3000..6000) vs prediction:")
for i, s in enumerate(starts):
    summary.append(f"    start {s:5.1f}: simulated {rel[i].mean():5.1f} +- {rel[i].std():.1f} deg | "
                   f"energy-label prediction {pred[i,11]:5.2f} | trapped orbit vanishes at {thE_bif:.1f}")
SCAN_CSV = os.path.join(DATA, "offset_startscan_runs.csv")
scan = np.loadtxt(SCAN_CSV, delimiter=",", skiprows=1) if os.path.exists(SCAN_CSV) else None
if scan is not None:
    summary.append("(4) start scan at Q = 48000 (offset_startscan_runs.csv, 8 slow phases) vs energy-label prediction:")
    for i, s in enumerate(starts):
        v = scan[scan[:, 0] == s, 2]
        if len(v):
            summary.append(f"    start {s:5.1f}: simulated {v.mean():6.2f} +- {v.std():.2f} deg | prediction {pred[i,11]:6.2f}"
                           f" (prediction - sim {pred[i,11]-v.mean():+.2f})")
else:
    print("WARNING: data/offset_startscan_runs.csv not found; run offset_theory.py, then this script again.")
with open(os.path.join(DATA, "trapped_orbit_summary.txt"), "w") as fh:
    fh.write("\n".join(summary) + "\n")
print("\n".join(summary))

# ============================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
st = branch[:, 5] < 1 + 1e-4
ax[0].plot(branch[st, 3], branch[st, 4], "-", color="tab:blue", lw=2, label="trapped periodic orbit (stable)")
if (~st).any():
    ax[0].plot(branch[~st, 3], branch[~st, 4], "--", color="tab:blue", label="trapped orbit (unstable)")
eq = np.linspace(20, 120, 50)
ax[0].plot(eq, 0.5 * np.ones_like(eq), color="k", lw=1, ls="-")
ax[0].plot(eq[eq > thE_bif], 0.5 * np.ones((eq > thE_bif).sum()), color="w", lw=1, ls=(0, (3, 3)))
ax[0].text(22, 0.47, "in-phase mode: stable (solid) / unstable (dashed)", fontsize=7)
ax[0].axvline(thE_bif, color="tab:purple", ls=":", label=fr"orbit vanishes: $\theta_E$={thE_bif:.1f}°")
ax[0].axvline(THETA_C, color="tab:red", ls="--", label=fr"$\theta_c$ = {THETA_C:.1f}°")
ax[0].axvspan(rel[starts == 90].min(), rel[starts == 90].max(), color="tab:green", alpha=0.3,
              label="damped release from 90°")
ax[0].set_xlabel(r"total-energy amplitude $\theta_E$ (deg)")
ax[0].set_ylabel(r"share of energy in pendulum 1, $E_1/(E_1+E_2)$")
ax[0].set_title(r"(a) undamped trapped orbit, $\kappa=0.05\,\omega_0^2$")
ax[0].set_ylim(0.45, 1.01)
ax[0].legend(fontsize=7, loc="center right")

Ls = np.linspace(1.0, 3.3, 200)
ax[1].plot(Ls, lobe_area_closed(Ls), "k-", label=r"separatrix lobe area $S=2(\alpha-\sin\alpha)$")
L0, A0, Lr90 = pred[i90, 8], pred[i90, 9], pred[i90, 10]
ax[1].axhline(A0, color="tab:green", ls="--",
              label=fr"orbit from 90°: $I_0=\pi-2E(2/\Lambda_0)$ = {A0:.3f} (conserved)")
ax[1].plot([L0], [A0], "s", color="tab:green", mfc="none", label=fr"start: $\Lambda_0$ = {L0:.3f}")
ax[1].plot([Lr90], [A0], "o", color="tab:green", label=fr"trap opens: $\Lambda_r$ = {Lr90:.3f}")
ax[1].axvline(2.0, color="tab:red", ls=":", label=r"$\Lambda=2$: $\theta_c$")
ax[1].axvline(1.0, color="tab:purple", ls=":", label=r"$\Lambda=1$: trapped state vanishes")
ax[1].set_xlabel(r"nonlinearity $\Lambda=E/(8\kappa)$ (decreases with friction)")
ax[1].set_ylabel(r"area in the $(\varphi, z)$ plane")
ax[1].set_title("(b) averaged theory: trap opens when lobe area = orbit area", fontsize=9)
ax[1].legend(fontsize=7, loc="upper left")

sd_ = np.linspace(76.0, 122.0, 185)
ax[2].plot(sd_, [predict_release_energy(x, K_RATIO)[0] for x in sd_], "-", color="tab:green",
           label="parameter-free prediction, eqs. (9), (12), (13)")
if scan is not None:
    mu = np.array([scan[scan[:, 0] == s, 2].mean() for s in starts])
    sdv = np.array([scan[scan[:, 0] == s, 2].std() for s in starts])
    ax[2].errorbar(starts, mu, yerr=sdv, fmt="o", color="k", capsize=3,
                   label=r"full simulation, $Q$ = 48 000 (8 slow phases)")
else:
    ax[2].errorbar(starts, rel.mean(axis=1), yerr=rel.std(axis=1), fmt="o", color="0.5", capsize=3,
                   label=r"full simulation, $Q$ = 3000–6000")
ax[2].axhline(thE_bif, color="tab:purple", ls=":", label="trapped orbit vanishes")
ax[2].axhline(THETA_C, color="tab:red", ls="--", label=r"$\theta_c$")
ax[2].set_xlabel(r"start angle $\theta_0$ (deg)")
ax[2].set_ylabel(r"release angle $\theta_E$ at $s_2=50\%$ (deg)")
ax[2].set_title("(c) the release angle remembers the start angle")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig5_trapped_orbit.png"), dpi=150)
print("fig5 done")
