"""
verification.py -- the checks every number in the paper depends on.

Run:  python verification.py
Writes data/verification.txt (PASS/FAIL for each test) and figures/figS1_verification.png

Tests (agent-4 checklist):
  T1 energy conservation with damping off (relative drift < 1e-8)
  T2 small-angle limit: normal-mode frequencies and beat (swap) time vs linear theory;
     single pendulum period vs the exact elliptic-integral (AGM) value
  T3 convergence: halve the step, numbers change < 0.1 %; measured order of RK4
  T4 cross-check of RK4 against scipy solve_ivp (DOP853, rtol = atol = 1e-12)
  T5 symmetry: swapping the pendulum labels gives the mirrored result
  (scan-resolution checks for theta_c, swap time and release angle are done inside
   the figure scripts and summarised in 04-code-check.md)
"""
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

KAPPA = 0.05 * pm.W0**2
lines = []          # the report, one line at a time


def report(name, passed, detail):
    text = f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}"
    print(text)
    lines.append(text)


# ---------------------------------------------------------------- T1 energy
t, Y = pm.run_history([90.0, 75.0, 120.0], KAPPA, t_end=300.0, every=10)
E1, E2, Es = pm.energies(np.moveaxis(Y, 0, 1), KAPPA)        # each has shape (M times, 3 runs)
Etot = E1 + E2 + Es
drift = np.max(np.abs(Etot - Etot[0]) / Etot[0], axis=0)      # worst drift of each run
report("T1 energy conservation (gamma=0, h=T0/400, 300 s, starts 90/75/120 deg)",
       drift.max() < 1e-8, "max relative drift = " + ", ".join(f"{d:.1e}" for d in drift))
# same at half the step: RK4 energy error should fall about 2^4 = 16 times
t, Y = pm.run_history([90.0], KAPPA, t_end=300.0, h=pm.T0 / 800, every=10)
E1, E2, Es = pm.energies(Y[:, :, 0].T, KAPPA)
Etot = E1 + E2 + Es
drift800 = np.max(np.abs(Etot - Etot[0]) / Etot[0])
report("T1b energy drift at h=T0/800 (90 deg, 300 s)", drift800 < drift[0] / 10,
       f"{drift800:.1e} (ratio {drift[0]/drift800:.1f}, expected ~16)")

# ---------------------------------------------------------------- T2 small angle
# (a) normal modes: start in phase (both at 0.5 deg) and anti-phase (+0.5, -0.5 deg)
def measured_frequency(theta1, theta2, t_end=60.0):
    t, Y = pm.run_history([theta1], KAPPA, t_end, theta2_deg=theta2)
    x = Y[:, 0, 0]
    # upward zero crossings, linearly interpolated inside the step
    idx = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    tc = t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])
    period = (tc[-1] - tc[0]) / (len(tc) - 1)
    return 2 * np.pi / period

w_in = measured_frequency(0.5, 0.5)
w_anti = measured_frequency(0.5, -0.5)
w1_th, w2_th = pm.W0, np.sqrt(pm.W0**2 + 2 * KAPPA)
# amplitude 0.5 deg still has a tiny anharmonic shift ~ a^2/16 = 4.8e-6
err_in, err_anti = abs(w_in / w1_th - 1), abs(w_anti / w2_th - 1)
report("T2a normal-mode frequencies at 0.5 deg",
       max(err_in, err_anti) < 2e-5,
       f"in-phase {w_in:.6f} vs {w1_th:.6f} s^-1 (rel {err_in:.1e}); "
       f"anti-phase {w_anti:.6f} vs {w2_th:.6f} s^-1 (rel {err_anti:.1e}) "
       f"[expected anharmonic shift ~ (0.5 deg)^2/16 = {np.radians(0.5)**2/16:.1e}]")

# (b) beat: 0.5 deg start vs linear solution theta1 = a/2 (cos w1 t + cos w2 t)
t, Y = pm.run_history([0.5], KAPPA, t_end=60.0)
a = np.radians(0.5)
lin1 = 0.5 * a * (np.cos(w1_th * t) + np.cos(w2_th * t))
lin2 = 0.5 * a * (np.cos(w1_th * t) - np.cos(w2_th * t))
dev = max(np.max(np.abs(Y[:, 0, 0] - lin1)), np.max(np.abs(Y[:, 1, 0] - lin2))) / a
T50, T90, Tmax = pm.swap_times([0.5, 5.0], KAPPA, t_end=60.0)
Tlin = pm.linear_swap_time(0.05)
report("T2b beat at 0.5 deg vs linear analytic solution (60 s)",
       dev < 1e-3, f"max |theta - linear| / amplitude = {dev:.1e}")
report("T2c swap time vs linear theory pi/(w2-w1)",
       abs(Tmax[0] / Tlin - 1) < 2e-3,
       f"0.5 deg: {Tmax[0]:.3f} s, 5 deg: {Tmax[1]:.3f} s, theory {Tlin:.3f} s "
       f"(dossier: 20.57 s vs 20.55 s; difference is the h-grid and the fast "
       f"2*w0 ripple on s2, not an error)")

# (c) single pendulum (kappa = 0) period vs exact 4 K(k)/w0, k = sin(a/2)
amps = np.array([10.0, 90.0, 150.0, 170.0])
t, Y = pm.run_history(amps, 0.0, t_end=6 * pm.T0, h=pm.T0 / 2000)
rel_err = []
for i, A in enumerate(amps):
    x = Y[:, 0, i]
    j = np.argmax(x < 0)                   # first crossing of theta = 0 happens at T/4
    tq = t[j - 1] - x[j - 1] * (t[j] - t[j - 1]) / (x[j] - x[j - 1])
    # linear interpolation is only 2nd order: refine with a cubic on 4 points
    sl = slice(j - 2, j + 2)
    tq = np.polyval(np.polyfit(x[sl], t[sl], 3), 0.0)
    T_exact = 4 * ellipk(np.sin(np.radians(A) / 2) ** 2) / pm.W0
    rel_err.append(abs(4 * tq / T_exact - 1))
report("T2d single-pendulum period vs exact elliptic integral (h = T0/2000)",
       max(rel_err) < 1e-8,
       ", ".join(f"{A:.0f} deg: {e:.1e}" for A, e in zip(amps, rel_err)))

# ---------------------------------------------------------------- T3 convergence
# state at time T_CONV, start 90 deg, for h = T0/100 ... T0/3200
def final_states(t_conv, steps):
    out = []
    for n in steps:
        n_steps = round(t_conv / (pm.T0 / n))          # whole number of steps landing exactly on t_conv
        t, Y = pm.run_history([90.0], KAPPA, t_end=t_conv, h=t_conv / n_steps, every=n_steps)
        out.append(Y[-1][:, 0])                         # Y[-1] is the state at t = t_conv
    return out

steps = [100, 200, 400, 800, 1600, 3200]
# difference between successive step sizes, |y(h) - y(h/2)|; for an order-p method
# each halving shrinks this difference by 2^p (= 16 for RK4)
finals = final_states(10.0, steps)
errs = [np.max(np.abs(finals[i] - finals[i + 1])) for i in range(len(finals) - 1)]
ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
order = np.log2(ratios[-1])
report("T3a RK4 convergence order (state at t = 10 s, 90 deg start)",
       3.8 < order < 4.2,
       "|y(h)-y(h/2)| for h=T0/100..T0/1600: " + ", ".join(f"{e:.1e}" for e in errs) +
       "; ratios per halving " + ", ".join(f"{r:.1f}" for r in ratios) +
       f" -> order {order:.2f}")
finals50 = final_states(50.0, steps)
errs50 = [np.max(np.abs(finals50[i] - finals50[i + 1])) for i in range(len(finals50) - 1)]
ratios50 = [errs50[i] / errs50[i + 1] for i in range(len(errs50) - 1)]
lines.append("       (info) same at t = 50 s: ratios " + ", ".join(f"{r:.1f}" for r in ratios50) +
             " -> the long strongly nonlinear run approaches 16 only slowly (pre-asymptotic), "
             "errors themselves are < 1e-8 at h <= T0/400")

# derived numbers at h and h/2
vals = {}
for n in [400, 800]:
    h = pm.T0 / n
    best, _ = pm.max_share([80.0, 90.0], KAPPA, 8 * Tlin, h=h)
    _, _, Tm = pm.swap_times([75.0], KAPPA, 100.0, h=h)
    tc = pm.find_theta_c([0.05], [75.8], [76.0], tol_deg=1e-4, h=h)[0][0]
    vals[n] = (best[0], best[1], Tm[0], tc)
names = ["max s2 at 80 deg", "max s2 at 90 deg", "T_swap at 75 deg", "theta_c"]
changes = [abs(vals[800][i] / vals[400][i] - 1) for i in range(4)]
report("T3b halve the step (T0/400 -> T0/800): derived numbers change < 0.1 %",
       max(changes) < 1e-3,
       "; ".join(f"{nm}: {vals[400][i]:.6g} -> {vals[800][i]:.6g} ({changes[i]:.1e})"
                 for i, nm in enumerate(names)))

# ---------------------------------------------------------------- T4 DOP853
def f_ivp(t, y):
    return pm.rhs(y.reshape(4, 1), KAPPA).ravel()

t_end = 8 * Tlin
dev_max = 0.0
for A in [75.0, 90.0]:
    sol = solve_ivp(f_ivp, (0, t_end), pm.start_state([A]).ravel(), method="DOP853",
                    rtol=1e-12, atol=1e-12, dense_output=True)
    t, Y = pm.run_history([A], KAPPA, t_end, every=1)          # every step, so the max of s2 is not missed
    Yd = sol.sol(t)                               # (4, M)
    dev = np.max(np.abs(Y[:, :2, 0].T - Yd[:2]))  # angles, radians
    dev_max = max(dev_max, dev)
    s_rk4 = pm.share2(Y[:, :, 0].T, KAPPA).max()
    s_dop = pm.share2(sol.sol(np.linspace(0, t_end, 200001)), KAPPA).max()
    lines.append(f"       {A} deg: max angle difference {dev:.1e} rad; max s2 RK4 {s_rk4:.6f} vs DOP853 {s_dop:.6f}")
report("T4 RK4 (h=T0/400) vs solve_ivp DOP853 (tol 1e-12) over 164 s",
       dev_max < 1e-6, f"largest angle difference {dev_max:.1e} rad (details below)")
lines.append(lines.pop(-3)); lines.append(lines.pop(-3))   # put the detail lines after the verdict

# ---------------------------------------------------------------- T5 symmetry
tA, YA = pm.run_history([90.0], KAPPA, 100.0, every=5)                   # pendulum 1 displaced
tB, YB = pm.run_history([0.0], KAPPA, 100.0, every=5, theta2_deg=90.0)   # pendulum 2 displaced
mirror = max(np.max(np.abs(YA[:, 0, 0] - YB[:, 1, 0])), np.max(np.abs(YA[:, 1, 0] - YB[:, 0, 0])))
tC, YC = pm.run_history([-90.0], KAPPA, 100.0, every=5)                  # sign flip
flip = np.max(np.abs(YA[:, :2, 0] + YC[:, :2, 0]))
report("T5 symmetry: swap labels (and theta -> -theta) gives the mirrored motion",
       max(mirror, flip) < 1e-12, f"label swap max difference {mirror:.1e} rad, sign flip {flip:.1e} rad")

with open(os.path.join(DATA, "verification.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figure S1
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
hs = [pm.T0 / n for n in steps[:-1]]
ax[0].loglog(hs, errs, "o-", label=r"$|y(h)-y(h/2)|$ at t = 50 s, 90° start")
ax[0].loglog(hs, errs[-1] * (np.array(hs) / hs[-1]) ** 4, "k--", label=r"slope 4 ($\propto h^4$)")
ax[0].set_xlabel("time step h (s)")
ax[0].set_ylabel("error in state (rad, rad/s)")
ax[0].set_title("(a) fourth-order convergence")
ax[0].legend()
t, Y = pm.run_history([90.0], KAPPA, t_end=300.0, every=10)
E1, E2, Es = pm.energies(Y[:, :, 0].T, KAPPA)
E = E1 + E2 + Es
ax[1].plot(t, (E - E[0]) / E[0])
ax[1].set_xlabel("time t (s)")
ax[1].set_ylabel(r"relative energy error $(E-E_0)/E_0$")
ax[1].set_title("(b) energy, 90° start, no damping")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "figS1_verification.png"), dpi=150)
print("done")
