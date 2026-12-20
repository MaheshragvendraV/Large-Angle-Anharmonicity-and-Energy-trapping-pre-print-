"""
threshold_theory.py -- the published threshold formulas, and an independent check of the
"factor 2" in the coupling (pass 2, Agent 4).

Can be imported (functions below) or run as a script:  python threshold_theory.py

THE QUESTION
------------
Manevitch & Romeo (2015, "M&R") write the pendulums as
    q_j'' + sin q_j + eps*beta*(q_j - q_{3-j}) = 0      (time in units of 1/w0)
which is OUR equation (1) with eps*beta = kappa/w0^2 if read literally.
Agent 2 found that their threshold formula Eq. (14) only matches our simulation if one uses
eps*beta = kappa/(2 w0^2) instead. Is that factor 2 real?

HOW WE CHECK IT (no formula from the papers is used in step 1)
----------------------------------------------------------------
1. Do the averaging ourselves. For slow motion, each pendulum swings almost harmonically:
       q1 = a1 cos(psi),   q2 = a2 cos(psi + Delta)
   (a1, a2 = slowly changing amplitudes, Delta = slowly changing phase difference).
   Average the potential energy over one fast cycle psi = 0 ... 2 pi (numerically, by a sum):
       V = (1 - cos q1) + (1 - cos q2) + (k/2) (q1 - q2)^2,      k = kappa / w0^2.
   With a1 = A sqrt((1+z)/2), a2 = A sqrt((1-z)/2)  (A^2 = a1^2 + a2^2 is fixed by the energy,
   z = imbalance), the averaged energy has the form
       Vbar = c0 + cJ * [J0(a1) + J0(a2)] + cx * sqrt(1 - z^2) cos(Delta)
   We FIT cJ and cx to the numerically averaged values, by least squares.
   By hand one expects cJ = -1 and cx = -k A^2 / 4.
   M&R's slow Hamiltonian, Eq. (8), has the ratio (exchange term) / (Bessel term) = eps*beta*A^2/2.
   So M&R agrees with the averaging only if eps*beta*A^2/2 = k A^2/4, i.e. eps*beta = k/2.

2. Threshold from our OWN averaged energy: trapping starts when the start point (z = 1, all
   energy in pendulum 1) has the same averaged energy as the in-phase point (z = 0, Delta = 0),
   which is the saddle. Solve for the start amplitude A. Compare with M&R Eq. (14) evaluated
   both ways (eps = k and eps = k/2) and with the simulated theta_c.

3. Second, independent number: the pitchfork (in-phase mode becomes unstable). M&R Eq. (13)
   and Kovaleva Eq. (4.2) give it in terms of Q = sqrt(a1^2 + a2^2). In the in-phase mode each
   pendulum has amplitude Q/sqrt(2). We compare with the EXACT pitchfork of the full equations
   (Hill / Floquet test of the in-phase mode, as in fig5_trapped_orbit.py) for every coupling.

Outputs: data/factor2_check.txt, data/theory_thresholds.csv (curves for Figure 2)
Run time: about 30 s.
"""
import os
import numpy as np
from scipy.special import j0, j1, jv
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import pendulum_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


# ------------------------------------------------------------------ published formulas
# (a = start amplitude of pendulum 1 in rad; it equals M&R's k2 = sqrt(N)/w and Kovaleva's Q)

def mr_eq14(a):
    """M&R Eq. (14), localisation threshold: returns eps (with beta = 1)."""
    return (2.0 / a**2) * (1 + j0(a) - 2 * j0(a / np.sqrt(2)))


def mr_eq13(a):
    """M&R Eq. (13), in-phase mode becomes unstable, as printed (beta = 1, sqrt(N)/w = a):
       eps = 1/4 [ -J0(x) + 2 w sqrt(2/N) J1(x) + J2(x) ],  x = a/sqrt(2).  (This equals J2(x)/2.)"""
    x = a / np.sqrt(2)
    return 0.25 * (-j0(x) + (2 * np.sqrt(2) / a) * j1(x) + jv(2, x))


def kov_eq43(Q):
    """Kovaleva, Smirnov & Manevitch (2017) Eq. (4.3), localisation; their Eq. (2.1) has beta*sin(q_j - q_{3-j}), i.e. coupling potential beta[1 - cos(q1-q2)]."""
    return (-1 - j0(Q) + 2 * j0(Q / np.sqrt(2))) / (-1 + j0(Q))


def kov_eq42(Q):
    """Kovaleva et al. Eq. (4.2), in-phase mode becomes unstable (same as M&R 13 with eps = k/2)."""
    x = Q / np.sqrt(2)
    return -0.5 * j0(x) + (np.sqrt(2) / Q) * j1(x) + 0.5 * jv(2, x)


def invert(formula, target, lo_deg=1.0, hi_deg=179.0):
    """Find the amplitude (deg) at which formula(a) = target. NaN if there is no solution."""
    aa = np.radians(np.linspace(lo_deg, hi_deg, 2000))
    f = formula(aa) - target
    j = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    if len(j) == 0:
        return np.nan
    return np.degrees(brentq(lambda x: formula(x) - target, aa[j[0]], aa[j[0] + 1], xtol=1e-14))


def q_to_thetaE_inphase(Q_deg):
    """In the in-phase mode each pendulum swings with Q/sqrt(2). Total energy 2 w0^2 (1 - cos(Q/sqrt2)),
    expressed as the amplitude one pendulum would need for that energy (theta_E, eq. 5)."""
    a = np.radians(Q_deg) / np.sqrt(2)
    return pm.equivalent_amplitude_deg(2 * pm.W0**2 * (1 - np.cos(a)))


# ------------------------------------------------------------------ step 1: our own averaging
PSI = 2 * np.pi * np.arange(4096) / 4096           # fast phase, one full cycle


def averaged_potential(a1, a2, Delta, k):
    """Average of V = (1-cos q1) + (1-cos q2) + (k/2)(q1-q2)^2 over one fast cycle (units of w0^2)."""
    q1 = a1 * np.cos(PSI)
    q2 = a2 * np.cos(PSI + Delta)
    V = (1 - np.cos(q1)) + (1 - np.cos(q2)) + 0.5 * k * (q1 - q2) ** 2
    return V.mean()


def fit_averaged_form(A, k):
    """Least-squares fit of Vbar(z, Delta) = c0 + cJ [J0(a1)+J0(a2)] + cx sqrt(1-z^2) cos(Delta)."""
    rows, rhs = [], []
    for z in np.linspace(-0.95, 0.95, 21):
        for D in np.linspace(0, 2 * np.pi, 13):
            a1, a2 = A * np.sqrt((1 + z) / 2), A * np.sqrt((1 - z) / 2)
            rows.append([1.0, j0(a1) + j0(a2), np.sqrt(1 - z**2) * np.cos(D)])
            rhs.append(averaged_potential(a1, a2, D, k))
    coef, res, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    worst = np.max(np.abs(np.array(rows) @ coef - np.array(rhs)))
    return coef, worst


def own_threshold_deg(k):
    """Start amplitude A at which Vbar(start: z=1) = Vbar(saddle: z=0, Delta=0), from OUR averaging.
    (The kinetic part of the averaged energy depends only on A, so it cancels.)"""
    def g(A):
        start = averaged_potential(A, 0.0, 0.0, k)
        saddle = averaged_potential(A / np.sqrt(2), A / np.sqrt(2), 0.0, k)
        return start - saddle
    aa = np.radians(np.linspace(5, 179, 600))
    gg = np.array([g(x) for x in aa])
    j = np.where(np.sign(gg[:-1]) != np.sign(gg[1:]))[0]
    return np.degrees(brentq(g, aa[j[0]], aa[j[0] + 1], xtol=1e-13)) if len(j) else np.nan


# ------------------------------------------------------------------ step 3: exact pitchfork
TOL = dict(method="DOP853", rtol=1e-11, atol=1e-12)


def hill_trace(a, k):
    """Trace of the monodromy matrix of u'' = -(w0^2 cos Theta + 2 kappa) u along the in-phase
    motion Theta(t) with amplitude a (rad). |trace| < 2: in-phase mode stable."""
    from scipy.special import ellipk
    T = 4 * ellipk(np.sin(a / 2) ** 2) / pm.W0
    kappa = k * pm.W0**2

    def f(t, y):
        Th, Thd, u1, u1d, u2, u2d = y
        c = pm.W0**2 * np.cos(Th) + 2 * kappa
        return [Thd, -pm.W0**2 * np.sin(Th), u1d, -c * u1, u2d, -c * u2]
    y = solve_ivp(f, (0, T), [a, 0, 1, 0, 0, 1], **TOL).y[:, -1]
    return y[2] + y[5]


def exact_pitchfork_deg(k):
    """In-phase amplitude (deg, per pendulum) where the in-phase mode first loses stability."""
    aa = np.radians(np.arange(2.0, 120.0, 1.0))
    tr = np.array([hill_trace(x, k) for x in aa]) - 2
    j = np.where(np.sign(tr[:-1]) != np.sign(tr[1:]))[0][0]
    return np.degrees(brentq(lambda x: hill_trace(x, k) - 2, aa[j], aa[j + 1], xtol=1e-12))



# ------------------------------------------------------------------ curves for Figure 2
def write_theory_curves():
    """Evaluate every threshold formula on a fine kappa grid; save data/theory_thresholds.csv; return the array."""
    kk = np.round(np.linspace(0.004, 0.105, 102), 5)
    rows = []
    for k in kk:
        Qh = invert(mr_eq13, k / 2)
        rows.append([k, invert(mr_eq14, k / 2), invert(mr_eq14, k), invert(kov_eq43, k),
                     Qh, Qh / np.sqrt(2), q_to_thetaE_inphase(Qh),
                     np.degrees(np.sqrt(32 * k)), pm.estimate_theta_c_deg(k)])
    rows = np.array(rows)
    np.savetxt(os.path.join(DATA, "theory_thresholds.csv"), rows, delimiter=",", fmt="%.6f",
               header="kappa_over_w0sq,MR_eq14_eps_k_over_2_deg,MR_eq14_eps_k_literal_deg,Kovaleva_eq4p3_sine_coupling_deg,"
                      "MR_eq13_eps_k_over_2_Q_deg,inphase_instability_per_pendulum_amp_deg,inphase_instability_thetaE_deg,"
                      "cubic_dimer_sqrt32k_deg,estimate_eq10_deg", comments="")
    return rows

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    out = []
    say = lambda s="": (print(s), out.append(s))
    sim = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
    K_SIM, TC_SIM = sim[:, 0], sim[:, 1]

    say("STEP 1  our own averaging of the potential over one fast cycle, fitted to")
    say("        Vbar = c0 + cJ [J0(a1)+J0(a2)] + cx sqrt(1-z^2) cos(Delta)")
    say("   k=kappa/w0^2   A(deg)     cJ        cx       cx/(k A^2/4)   fit error   ratio cx/cJ  vs  M&R eps*A^2/2 with eps=k | eps=k/2")
    for k in [0.01, 0.05, 0.10]:
        for A_deg in [30.0, 75.0, 110.0]:
            A = np.radians(A_deg)
            (c0, cJ, cx), worst = fit_averaged_form(A, k)
            ratio = cx / cJ
            say(f"   {k:6.3f}      {A_deg:6.1f}   {cJ:8.5f}  {cx:9.6f}   {cx/(k*A**2/4):8.5f}     {worst:.1e}"
                f"     {ratio:9.6f}   {k*A**2/2:9.6f} | {0.5*k*A**2/2:9.6f}")
    say("   -> cJ = -1 and cx = -k A^2/4 exactly (fit error ~1e-16): the exchange-to-Bessel ratio is k A^2/4.")
    say("      M&R Eq. (8) has eps*beta*A^2/2, so it matches our equation (1) only with eps*beta = kappa/(2 w0^2).")
    say("      (Same result by projecting the force: <-k(q1-q2) e^{-i w t}> gives i k (phi1-phi2)/(2w), not i k (phi1-phi2)/w.)")
    say()

    say("STEP 2  threshold theta_c (deg): simulation vs our averaging vs M&R Eq. (14) both ways vs Kovaleva (4.3)")
    say("   k        sim      own-avg   M&R14 eps=k/2   M&R14 eps=k   Kov4.3 (sine)   cubic sqrt(32k)   own/sim-1   M&R(k/2)/sim-1  M&R(k)/sim-1")
    for k, tc in zip(K_SIM, TC_SIM):
        own = own_threshold_deg(k)
        h = invert(mr_eq14, k / 2)
        f = invert(mr_eq14, k)
        kv = invert(kov_eq43, k)
        cub = np.degrees(np.sqrt(32 * k))
        say(f"   {k:6.4f}  {tc:8.3f}  {own:8.3f}   {h:8.3f}       {f:8.3f}      {kv:8.3f}        {cub:8.3f}"
            f"        {100*(own/tc-1):+6.2f}%     {100*(h/tc-1):+6.2f}%       {100*(f/tc-1):+6.2f}%")
    say("   Small-coupling limit: M&R (14) -> eps = a^2/64. With eps = k/2 this is a = sqrt(32k) (the cubic dimer, which")
    say("   the simulation approaches: +0.4 % at k = 0.005). With eps = k it is a = sqrt(64k), i.e. sqrt(2) = 1.41 x too large.")
    say()

    say("STEP 3  pitchfork (in-phase mode unstable): exact Hill/Floquet test vs M&R Eq. (13) / Kovaleva Eq. (4.2)")
    say("   formulas give Q = sqrt(a1^2+a2^2); per-pendulum amplitude = Q/sqrt(2); theta_E = energy-equivalent amplitude")
    say("   k        exact a_pf  exact thE |  M&R13 eps=k/2: Q, Q/sqrt2, thE  |  Kov4.2: Q   |  M&R13 eps=k: Q/sqrt2, thE")
    pf_rows = {}
    for k in K_SIM:
        a_ex = exact_pitchfork_deg(k)
        th_ex = pm.equivalent_amplitude_deg(2 * pm.W0**2 * (1 - np.cos(np.radians(a_ex))))
        Qh = invert(mr_eq13, k / 2)
        Qk = invert(kov_eq42, k)
        Qf = invert(mr_eq13, k)
        pf_rows[round(k, 4)] = (a_ex, th_ex, Qh, q_to_thetaE_inphase(Qh))
        say(f"   {k:6.4f}   {a_ex:8.3f}   {th_ex:8.3f} |  {Qh:7.3f} {Qh/np.sqrt(2):7.3f} {q_to_thetaE_inphase(Qh):7.3f}   |"
            f"  {Qk:7.3f}    |  {Qf/np.sqrt(2):7.3f} {q_to_thetaE_inphase(Qf):7.3f}")
    say("   -> with eps = k/2, M&R (13) gives the exact pitchfork to within 0.01 deg for every coupling. With eps = k it is far off.")
    say("   NOTE: Agent 2 compared Q = 52.14 deg directly with theta_E = 53.13 deg. These are different quantities:")
    say("   Q/sqrt(2) = 36.87 deg is the per-pendulum amplitude (exact: 36.870 deg), and as theta_E it is 53.1 deg.")
    say()

    say("VERDICT: the factor 2 is real. For OUR equation (1), M&R's formulas must be evaluated with eps*beta = kappa/(2 w0^2).")
    say("  Kovaleva et al. use beta = kappa/w0^2 directly (their averaging already has the 1/2). Whether M&R's Eq. (1)")
    say("  or their projection (Eqs. 4-6) carries the misprint cannot be decided from our side; say 'rescaled' in the text.")

    with open(os.path.join(DATA, "factor2_check.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")

    write_theory_curves()
    print("wrote data/factor2_check.txt and data/theory_thresholds.csv")
