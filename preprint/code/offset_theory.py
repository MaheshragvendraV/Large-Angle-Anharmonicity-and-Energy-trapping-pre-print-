"""
offset_theory.py -- MOVE 2: where do the two coupling-dependent offsets come from?   (Agent 4, pass 4)

THE TWO OFFSETS (draft v2)
  (a) release angle: the calibrated separatrix-area prediction is off by -0.7, -0.2, +1.1, +3.3, +6.9 deg
      (sim - pred at Q = 6000, start 1.186 theta_c) for kappa/w0^2 = 0.01 ... 0.10;
  (b) slowing slope B is 3-6 % below w0/kappa, and the one-line threshold sqrt(32 k) is 4.5 % / 9.9 % low.

HYPOTHESES TESTED (in the order asked), units w0 = 1 inside the theory, k = kappa/w0^2:
  H1+H2  better averaging of the pendulum itself:
         "E1"  exact pendulum in action-angle variables (elliptic integrals; every harmonic of the swing),
               spring self-term k q^2/2 put inside each pendulum exactly, cross term -k q1 q2 averaged to
               first order:  H = e(I1) + e(I2) - (k/2) sum_n b_n(I1) b_n(I2) cos(n Delta)
         "K2"  E1 + the second-order (k^2) Lie-transform correction from the non-resonant terms
               (harmonics 1 and 3; checked: reproduces the exact linear mode frequencies to O(k^2)).
  H3     non-adiabatic error: repeat the damped release runs at Q = 12000, 48000, 192000 (p -> 0).
  H4     definition / bookkeeping: what energy does Lambda measure?  Use the TOTAL energy
         E = (1 - cos th1) + (1 - cos th2) + k (th1 - th2)^2 / 2 (the same E that defines theta_E), and fix
         the constant with an EXACT anchor instead of the simulated theta_c:
           pitchfork (Lambda = 1): the in-phase swing loses stability where sin^2(a/2) = 2k (Lame band
           edge, see 07-offset-explanation.md), i.e. at total energy E = 8k.
         => "energy-anchored dimer":  Lambda = E / (8k),   c = k / w(E),
            w(E) = pi / (2 K(m)), m = E/4 = frequency of the in-phase swing with that energy.
         Predictions with NO fitted number:  theta_c from E(theta_c) = 16 k;  B = 1/c at E = 16 k;
         release from the paper's area criterion (eq. 9) with Lambda0 = E0/(8k), E_release = 8k Lambda_r.

Outputs: data/offset_theory.csv (table per kappa), data/offset_theory.txt (all numbers),
         data/offset_highQ_runs.csv, data/offset_startscan_runs.csv (simulations), figures/figS6_offset_theory.png
Run:     python offset_theory.py            (about 15 min: 12 for the high-Q simulations)
         python offset_theory.py --reuse    (re-reads the two simulation CSVs; about 3 min)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ellipk
from scipy.signal import find_peaks
import pendulum_model as pm
from adiabatic_theory import release_Lambda, predict_release_calibrated

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
W0 = pm.W0
K_LIST = [0.01, 0.025, 0.05, 0.075, 0.10]

# ------------------------------------------------------------------ simulation data already in data/
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
TC_SIM = {round(r[0], 4): r[1] for r in tab}                       # simulated theta_c (deg)
pf = np.loadtxt(os.path.join(DATA, "pitchfork_vs_coupling.csv"), delimiter=",", skiprows=1)
PF_HILL = {round(r[0], 4): r[2] for r in pf}                        # Hill/Floquet pitchfork, theta_E (deg)
sf = np.loadtxt(os.path.join(DATA, "slowing_fits.csv"), delimiter=",", skiprows=1)
B_SIM = {round(r[0], 4): r[3] for r in sf if r[1] == 0}             # fitted slope B (s), T_max measure
RATIO = 90.0 / TC_SIM[0.05]                                         # start = 1.186 theta_c
runs = np.genfromtxt(os.path.join(DATA, "adiabatic_breakdown_runs.csv"), delimiter=",", names=True)
REL_6000 = {k: runs["theta_E50_sim_deg"][np.isclose(runs["kappa_over_w0sq"], k) & (runs["Q"] == 6000)].mean()
            for k in K_LIST}


def total_energy(th_deg, k):
    """Total energy (units w0^2) of a start from rest: pendulum 1 at th, pendulum 2 at 0, spring stretched."""
    th = np.radians(th_deg)
    return (1 - np.cos(th)) + 0.5 * k * th**2


def thetaE_deg(E):
    """Energy-equivalent amplitude, eq. (5)."""
    return np.degrees(np.arccos(1 - E))


# ================================================================== H4: the energy-anchored dimer
def theta_c_energy(k):
    """theta_c from Lambda = 2  <=>  total start energy = 16 k."""
    return np.degrees(brentq(lambda x: (1 - np.cos(x)) + 0.5 * k * x**2 - 16 * k, 1e-6, np.pi))


def w_inphase(E):
    """Frequency (units w0) of the in-phase swing with total energy E: each pendulum has 1-cos a = E/2,
    so m = sin^2(a/2) = E/4, and the pendulum frequency is pi / (2 K(m))."""
    return np.pi / (2 * ellipk(E / 4))


def B_energy(k):
    """Slowing slope (s): B = 1/c with c = k/w(E) at the threshold energy E = 16 k (Lambda = 2, sqrt(Lambda-1) = 1)."""
    return w_inphase(16 * k) / k / W0


def release_energy(start_deg, k):
    """Area criterion (eq. 9) with Lambda = E_total / (8k). Returns release theta_E (deg), Lambda0, Lambda_r."""
    L0 = total_energy(start_deg, k) / (8 * k)
    Lr, _ = release_Lambda(L0)
    return thetaE_deg(8 * k * Lr), L0, Lr


def floquet_B(k, E):
    """Exact check of B: growth rate of an antisymmetric perturbation u'' = -(cos Theta + 2k) u along the
    in-phase swing Theta(t) with total energy E (the saddle of the slow flow). B = 1/rate (s)."""
    a = np.arccos(1 - E / 2)
    T = 4 * ellipk(np.sin(a / 2) ** 2)

    def f(t, y):
        c = np.cos(y[0]) + 2 * k
        return [y[1], -np.sin(y[0]), y[3], -c * y[2], y[5], -c * y[4]]
    y = solve_ivp(f, (0, T), [a, 0, 1, 0, 0, 1], method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    rate = np.arccosh(abs(y[2] + y[5]) / 2) / T
    return 1 / (rate * W0)


# ================================================================== H1+H2: exact-pendulum averaged models
NH = 6                                   # odd harmonics 1, 3, ..., 11 of the swing


def pendulum_table(k, amps):
    """For each amplitude a: energy e, action I, frequency w and Fourier coefficients b_n of one swing of
    q'' = -sin q - k q (pendulum + the spring's self-term), q(psi) = sum_n b_n cos(n psi)."""
    rows = []
    for a in amps:
        ev = lambda t, y: y[0]
        ev.terminal, ev.direction = True, -1
        s = solve_ivp(lambda t, y: [y[1], -np.sin(y[0]) - k * y[0]], (0, 50), [a, 0], events=ev,
                      rtol=1e-12, atol=1e-13, dense_output=True)
        Tq = s.t_events[0][0]                       # quarter period
        T, w = 4 * Tq, np.pi / (2 * Tq)
        tt = np.linspace(0, Tq, 2001)
        q, p = s.sol(tt)
        I = (4 / (2 * np.pi)) * trapezoid(p * p, tt)          # action = (1/2pi) loop integral of p dq
        b = [(8 / T) * trapezoid(q * np.cos(n * w * tt), tt) for n in range(1, 2 * NH, 2)]
        rows.append([a, 1 - np.cos(a) + 0.5 * k * a * a, I, w] + b)
    return np.array(rows)


NZ, ND = 2001, 401                                 # (z, Delta) grid for the areas
ZG, DG = np.linspace(0, 1, NZ), np.linspace(0, np.pi, ND)
Zm, Dm = np.meshgrid(ZG, DG, indexing="ij")


def area_pos(F):
    """Area of {F >= 0} for z in [0,1], Delta in [-pi, pi] (crossings found by linear interpolation)."""
    Fa, Fb = F[:-1], F[1:]
    both, one = (Fa >= 0) & (Fb >= 0), (Fa >= 0) != (Fb >= 0)
    frac = np.where(one, np.maximum(Fa, Fb) / np.where(one, np.abs(Fa - Fb), 1.0), 0.0)
    return 2 * trapezoid((ZG[1] - ZG[0]) * (both.sum(0) + frac.sum(0)), DG)


class ExactAveraged:
    """Slow Hamiltonian = energy in averaged action-angle variables (I1, I2, Delta = psi1 - psi2);
    J = I1 + I2, z = (I1 - I2)/J.  order=1: model E1;  order=2: model K2 (adds the k^2 terms)."""

    def __init__(self, k, order=1, n2=2):
        self.k, self.order, self.n2 = k, order, n2
        amps = np.radians(np.concatenate([np.linspace(0.2, 170, 500), np.linspace(170.2, 179.5, 30)]))
        tb = pendulum_table(k, amps)
        I = tb[:, 2]
        self.I_of_a = CubicSpline(tb[:, 0], I)
        self.e = CubicSpline(np.r_[0, I], np.r_[0, tb[:, 1]])
        self.w = CubicSpline(np.r_[0, I], np.r_[np.sqrt(1 + k), tb[:, 3]])
        self.dw = self.w.derivative()
        self.bs = [CubicSpline(I, tb[:, 4 + j] / np.sqrt(I)) for j in range(NH)]   # b_n / sqrt(I) is smooth
        self.dbs = [s.derivative() for s in self.bs]
        self.Imax = I[-1]

    def b(self, j, I):
        """b_n(I) and db_n/dI for n = 2j+1."""
        I = np.maximum(I, 1e-14)
        r = np.sqrt(I)
        return self.bs[j](I) * r, self.dbs[j](I) * r + self.bs[j](I) / (2 * r)

    def K2coef(self, J, z):
        """Second-order correction K2 = sum_j c_j(z) cos(j Delta), from K2 = (1/2) <{H1_nonres, W1}>_resonant,
        H1_nonres = sum_nu A_nu cos(nu.psi), W1 = sum_nu A_nu sin(nu.psi) / (nu.w). See 07, step H1."""
        k = self.k
        I1, I2 = J * (1 + z) / 2, np.maximum(J * (1 - z) / 2, 0)
        w1, w2, dw1, dw2 = self.w(I1), self.w(I2), self.dw(I1), self.dw(I2)
        B1 = [self.b(j, I1) for j in range(self.n2)]
        B2 = [self.b(j, I2) for j in range(self.n2)]
        terms = []
        for a in range(self.n2):
            for c in range(self.n2):
                n, m = 2 * a + 1, 2 * c + 1
                for sg in (+1, -1):                      # cos(n psi1 + m psi2) and cos(n psi1 - m psi2)
                    if sg == -1 and n == m:
                        continue                         # resonant: already in the first-order H
                    A = -0.5 * k * B1[a][0] * B2[c][0]
                    A1, A2 = -0.5 * k * B1[a][1] * B2[c][0], -0.5 * k * B1[a][0] * B2[c][1]
                    Om, Om1, Om2 = n * w1 + sg * m * w2, n * dw1, sg * m * dw2
                    R = A / Om
                    terms.append(((n, sg * m), A, A1, A2, R, A1 / Om - A * Om1 / Om**2, A2 / Om - A * Om2 / Om**2))
        out = {}
        for nu, A, A1, A2, _, _, _ in terms:
            for mu, _, _, _, R, R1, R2 in terms:
                nuR = nu[0] * R1 + nu[1] * R2            # (nu . grad)(A_mu / Om_mu)
                muA = mu[0] * A1 + mu[1] * A2            # (mu . grad) A_nu
                d, s = (nu[0] - mu[0], nu[1] - mu[1]), (nu[0] + mu[0], nu[1] + mu[1])
                if d[1] == -d[0]:
                    out[abs(d[0])] = out.get(abs(d[0]), 0) + 0.25 * (-A * nuR - muA * R)
                if s[1] == -s[0]:
                    out[abs(s[0])] = out.get(abs(s[0]), 0) + 0.25 * (A * nuR - muA * R)
        return out

    def H(self, J, z, D):
        scalar = np.ndim(z) == 0
        zz = np.atleast_1d(np.asarray(z, float))
        I1, I2 = J * (1 + zz) / 2, np.clip(J * (1 - zz) / 2, 0, None)
        E = self.e(I1) + self.e(I2)
        if zz.ndim == 2:                                 # the area grid: z varies along axis 0 only
            z1 = zz[:, 0]
            X = sum(self.b(j, J * (1 + z1) / 2)[0][:, None] * self.b(j, np.clip(J * (1 - z1) / 2, 0, None))[0][:, None]
                    * np.cos((2 * j + 1) * D) for j in range(NH))
            out = E - 0.5 * self.k * X
            if self.order == 2:
                out = out + sum(v[:, None] * np.cos(j * D) for j, v in self.K2coef(J, z1).items())
            return out
        X = sum(self.b(j, I1)[0] * self.b(j, I2)[0] * np.cos((2 * j + 1) * D) for j in range(NH))
        out = E - 0.5 * self.k * X
        if self.order == 2:
            out = out + sum(v * np.cos(j * D) for j, v in self.K2coef(J, zz).items())
        return float(out[0]) if scalar else out

    # start from rest: J = physical action of pendulum 1, level = true energy e(J) (pendulum 2 at rest)
    def J_start(self, th_deg):
        return float(self.I_of_a(np.radians(th_deg)))

    def theta_c(self):
        f = lambda th: self.e(self.J_start(th)) - self.H(self.J_start(th), 0.0, 0.0)
        ths = np.linspace(5, 175, 171)
        v = np.array([f(t) for t in ths])
        j = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
        return brentq(f, ths[j], ths[j + 1], xtol=1e-10)

    def saddle_rate(self, J, d=1e-4):
        """Rate at which orbits leave the saddle (z, Delta) = (0, 0): lambda^2 = -(2/J)^2 H_zz H_DD."""
        h0 = self.H(J, 0.0, 0.0)
        Hzz = (self.H(J, d, 0.0) - 2 * h0 + self.H(J, -d, 0.0)) / d**2
        HDD = (self.H(J, 0.0, d) - 2 * h0 + self.H(J, 0.0, -d)) / d**2
        return np.sqrt(-(2 / J) ** 2 * Hzz * HDD)

    def pitchfork_thetaE(self):
        f = lambda J: self.H(J, 1e-3, 0.0) - self.H(J, 0.0, 0.0)
        Js = np.linspace(1e-3, 1.8 * self.Imax, 400)
        v = np.array([f(J) for J in Js])
        j = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
        return thetaE_deg(self.H(brentq(f, Js[j], Js[j + 1]), 0.0, 0.0))

    def release(self, th0):
        J0 = self.J_start(th0)
        A0 = area_pos(-self.H(J0, Zm, Dm) + self.e(J0))                     # orbit through the start
        lobe = lambda J: area_pos(-self.H(J, Zm, Dm) + self.H(J, 0.0, 0.0))  # inside the separatrix
        Js = np.linspace(0.05 * J0, J0, 30)
        g = np.array([lobe(J) for J in Js]) - A0
        j = np.where((g[:-1] < 0) & (g[1:] >= 0))[0][0]
        Jr = brentq(lambda J: lobe(J) - A0, Js[j], Js[j + 1], xtol=1e-9)
        return thetaE_deg(self.H(Jr, 0.0, 0.0))                            # theta_E of the separatrix energy


# ================================================================== H3: damped runs at very large Q
P0 = {0.01: 83.8, 0.025: 32.9, 0.05: 16.3, 0.075: 10.7, 0.10: 7.9}   # slow periods (s), fig6 summary
Q_HIGH = [12000, 48000, 192000]
HQ_CSV = os.path.join(DATA, "offset_highQ_runs.csv")
SS_CSV = os.path.join(DATA, "offset_startscan_runs.csv")
STARTS = np.array([78, 80, 85, 90, 95, 100, 110, 120.0])


def damped_release(start, kr, Q, t_on):
    """Same protocol as fig6: friction switched on at t_on; release = first s2 >= 50 %; theta_E from total E.
    (s2 is tested every 4th RK4 step = every T0/100.)"""
    h, kappa, gamma = pm.H_DEFAULT, kr * W0**2, W0 / Q
    y = pm.start_state(start)
    th50 = np.full(len(start), np.nan)
    n = 0
    while np.isnan(th50).any() and n * h < 2e5:
        n += 1
        y = pm.rk4_step(y, h, kappa, np.where(n * h >= t_on, gamma, 0.0))
        if n % 4:
            continue
        E1, E2, Es = pm.energies(y, kappa)
        Et = E1 + E2 + Es
        new = np.isnan(th50) & (E2 / Et >= 0.5)
        th50 = np.where(new, pm.equivalent_amplitude_deg(Et), th50)
    return th50


def run_high_Q():
    K, Q, J = [a.ravel() for a in np.meshgrid(K_LIST, Q_HIGH, np.arange(8), indexing="ij")]
    start = np.array([RATIO * TC_SIM[round(k, 4)] for k in K])
    t_on = np.array([P0[k] for k in K]) * J / 8
    th = damped_release(start, K, Q.astype(float), t_on)
    np.savetxt(HQ_CSV, np.column_stack([K, Q, J, start, th]), delimiter=",", fmt="%.6g", comments="",
               header="kappa_over_w0sq,Q,phase_index,start_deg,theta_E50_sim_deg")


def run_start_scan(Q=48000.0, k=0.05):
    h = pm.H_DEFAULT
    t, Y = pm.run_history(STARTS, k * W0**2, 400, every=10)          # slow period of each start orbit
    per = []
    for i in range(len(STARTS)):
        s2 = pm.share2(Y[:, :, i].T, k * W0**2)
        win = int(round(pm.T0 / 2 / (10 * h)))
        s2 = np.convolve(s2, np.ones(win) / win, mode="same")
        pk, _ = find_peaks(s2, distance=int(0.3 * pm.linear_swap_time(k) / (10 * h)), prominence=0.002)
        per.append(np.mean(np.diff(t[pk])))
    S, J = [a.ravel() for a in np.meshgrid(STARTS, np.arange(8), indexing="ij")]
    th = damped_release(S, np.full(len(S), k), np.full(len(S), Q), np.repeat(per, 8) * J / 8)
    np.savetxt(SS_CSV, np.column_stack([S, J, th]), delimiter=",", fmt="%.6g", comments="",
               header="start_deg,phase_index,theta_E50_sim_deg   (kappa = 0.05 w0^2, Q = 48000)")


# ================================================================== main
if __name__ == "__main__":
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))

    # ---------- H3 simulations
    if not ("--reuse" in sys.argv and os.path.exists(HQ_CSV) and os.path.exists(SS_CSV)):
        print("running the high-Q simulations (about 12 min) ...", flush=True)
        run_high_Q()
        run_start_scan()
    hq = np.loadtxt(HQ_CSV, delimiter=",", skiprows=1)
    REL = {(k, 6000): REL_6000[k] for k in K_LIST}
    for k in K_LIST:
        for Q in Q_HIGH:
            REL[(k, Q)] = hq[np.isclose(hq[:, 0], k) & (hq[:, 1] == Q), 4].mean()

    # ---------- checks of the building blocks
    say("CHECK 1  exact pitchfork (Lame band edge sin^2(a/2) = 2k, i.e. total energy 8k) vs Hill/Floquet (fig5/threshold_theory)")
    for k in K_LIST:
        say(f"   k={k:5.3f}: theta_E(E=8k) = {thetaE_deg(8*k):8.4f} deg   Hill: {PF_HILL[round(k,4)]:8.4f} deg")
    say("CHECK 2  K2 in the linear limit must give -k^2 J/(8 w^3) (exact normal-mode frequencies to O(k^2))")
    m = ExactAveraged(0.05, order=2)
    say(f"   K2/J at J=1e-6: {m.K2coef(1e-6, np.array([0.3]))[0][0]/1e-6:.6e}   expected {-0.05**2/8/1.05**1.5:.6e}")
    say("CHECK 3  E(theta_c,sim)/(16k) for all 11 simulated couplings (Lambda = 2 <=> E = 16k):")
    for k, t in tab[:, :2]:
        say(f"   k={k:6.4f}  theta_c sim {t:9.4f}  E/(16k) = {total_energy(t, k)/(16*k):.6f}   theta_c from E=16k: {theta_c_energy(k):9.4f}  diff {theta_c_energy(k)-t:+.4f} deg")
    say()

    # ---------- the table per kappa
    rows = []
    say("TABLE  (deg; B in s)   sim = simulation;  each model: value (model - sim)")
    for k in K_LIST:
        kk = round(k, 4)
        tcs, start = TC_SIM[kk], RATIO * TC_SIM[kk]
        e1, k2 = ExactAveraged(k, 1), ExactAveraged(k, 2)
        tc_e1, tc_k2, tc_en, tc_4 = e1.theta_c(), k2.theta_c(), theta_c_energy(k), np.degrees(np.sqrt(32 * k))
        B_cub = 1 / (k * W0)
        B_e1 = 1 / (e1.saddle_rate(e1.J_start(tc_e1)) * W0)
        B_k2 = 1 / (k2.saddle_rate(k2.J_start(tc_k2)) * W0)
        B_en, B_fl = B_energy(k), floquet_B(k, 16 * k)
        pf_e1, pf_k2 = e1.pitchfork_thetaE(), k2.pitchfork_thetaE()
        r_cal = predict_release_calibrated(start, tcs)[0]
        r_e1, r_k2 = e1.release(start), k2.release(start)
        r_en, L0, Lr = release_energy(start, k)
        rel = [REL[(k, Q)] for Q in [6000] + Q_HIGH]
        Bs = B_SIM.get(kk, np.nan)
        rows.append([k, tcs, tc_4, tc_e1, tc_k2, tc_en, PF_HILL[kk], pf_e1, pf_k2, thetaE_deg(8 * k),
                     Bs, B_cub, B_e1, B_k2, B_en, B_fl, start, *rel, r_cal, r_e1, r_k2, r_en, L0, Lr])
        say(f" k={k:5.3f}  theta_c sim {tcs:7.2f} | eq4 {tc_4:7.2f} ({100*(tc_4/tcs-1):+5.1f}%)  E1 {tc_e1:7.2f} ({100*(tc_e1/tcs-1):+5.2f}%)"
            f"  K2 {tc_k2:7.2f} ({100*(tc_k2/tcs-1):+5.2f}%)  E=16k {tc_en:8.3f} ({100*(tc_en/tcs-1):+6.3f}%)")
        say(f"           pitchfork thE Hill {PF_HILL[kk]:6.2f} | E1 {pf_e1:6.2f}  K2 {pf_k2:6.2f}  E=8k {thetaE_deg(8*k):6.2f}")
        say(f"           B sim {Bs:6.3f} | w0/k {B_cub:6.3f} ({100*(B_cub/Bs-1):+5.1f}%)  E1 {B_e1:6.3f} ({100*(B_e1/Bs-1):+5.1f}%)"
            f"  K2 {B_k2:6.3f} ({100*(B_k2/Bs-1):+5.1f}%)  w(16k)/k {B_en:6.3f} ({100*(B_en/Bs-1):+5.2f}%)  exact Floquet {B_fl:6.3f} ({100*(B_fl/Bs-1):+5.2f}%)")
        say(f"           release sim Q=6000/12k/48k/192k: {rel[0]:6.2f} {rel[1]:6.2f} {rel[2]:6.2f} {rel[3]:6.2f} | calibrated cubic {r_cal:6.2f} ({r_cal-rel[0]:+5.2f} vs Q=6000)"
            f"  E1 {r_e1:6.2f} ({r_e1-rel[3]:+5.2f} vs 192k)  K2 {r_k2:6.2f} ({r_k2-rel[3]:+5.2f})  energy-anchored {r_en:6.2f} ({r_en-rel[0]:+5.2f} vs 6000, {r_en-rel[3]:+5.2f} vs 192k)")
    rows = np.array(rows)
    say()

    # ---------- the calibrated model with total energy (isolates the bookkeeping effect)
    say("BOOKKEEPING TEST: the paper's calibrated prediction, but with Lambda = 2 E_tot/E_tot(theta_c) (spring energy included)")
    for k in K_LIST:
        kk = round(k, 4)
        s = RATIO * TC_SIM[kk]
        Lr, _ = release_Lambda(2 * total_energy(s, k) / total_energy(TC_SIM[kk], k))
        v = thetaE_deg(total_energy(TC_SIM[kk], k) * Lr / 2)
        say(f"   k={k:5.3f}: {v:6.2f}   minus sim(Q=6000) = {v-REL_6000[k]:+.2f}   (paper version: {predict_release_calibrated(s, TC_SIM[kk])[0]-REL_6000[k]:+.2f})")
    say()

    # ---------- how well is B pinned down by the simulation? (refit slowing_scan.csv over sub-ranges)
    say("ROBUSTNESS OF THE SIMULATED B: refit T_max = A - B ln(delta) [+ C delta] over delta <= 3, 1, 0.3 deg")
    scan_sl = np.genfromtxt(os.path.join(DATA, "slowing_scan.csv"), delimiter=",", names=True)
    for k, lo in [(0.025, 1e-6), (0.05, 1e-6), (0.10, 1e-4)]:      # k = 0.1: delta < 1e-4 is irregular (fig3)
        sel = np.isclose(scan_sl["kappa_over_w0sq"], k) & (scan_sl["delta_deg"] >= lo)
        x, T = scan_sl["delta_deg"][sel], scan_sl["Tmax_s"][sel]
        out = []
        for hi in [3, 1, 0.3]:
            s = x <= hi
            for M in (np.column_stack([np.ones(s.sum()), -np.log(x[s])]),
                      np.column_stack([np.ones(s.sum()), -np.log(x[s]), x[s]])):
                out.append(np.linalg.lstsq(M, T[s], rcond=None)[0][1])
        say(f"   k={k:5.3f}: B between {min(out):.3f} and {max(out):.3f} s   (energy-anchored {B_energy(k):.3f}, exact Floquet {floquet_B(k, 16*k):.3f})")
    say()

    # ---------- start-angle scan at k = 0.05
    ss = np.loadtxt(SS_CSV, delimiter=",", skiprows=1)
    say("START SCAN k = 0.05, Q = 48000 (8 slow phases): sim mean +- sd | energy-anchored | calibrated cubic (paper)")
    scan = []
    for s in STARTS:
        v = ss[ss[:, 0] == s, 2]
        r = release_energy(s, 0.05)[0]
        c = predict_release_calibrated(s, TC_SIM[0.05])[0]
        scan.append([s, v.mean(), v.std(), r, c])
        say(f"   {s:5.0f}: {v.mean():6.2f} +- {v.std():4.2f} | {r:6.2f} ({r-v.mean():+5.2f}) | {c:6.2f} ({c-v.mean():+5.2f})")
    scan = np.array(scan)

    hdr = ("kappa_over_w0sq,thc_sim,thc_eq4,thc_E1,thc_K2,thc_E16k,pf_thE_hill,pf_thE_E1,pf_thE_K2,pf_thE_E8k,"
           "B_sim,B_w0_over_kappa,B_E1,B_K2,B_energy_anchored,B_exact_floquet,start_deg,"
           "rel_sim_Q6000,rel_sim_Q12000,rel_sim_Q48000,rel_sim_Q192000,rel_calibrated_cubic,rel_E1,rel_K2,"
           "rel_energy_anchored,Lambda0_energy,Lambda_release_energy")
    np.savetxt(os.path.join(DATA, "offset_theory.csv"), rows, delimiter=",", fmt="%.5f", header=hdr, comments="")
    with open(os.path.join(DATA, "offset_theory.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---------- figure S6
    kk = rows[:, 0]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    a = ax[0]
    for col, lab, mk in [(2, "eq. (4) $\\sqrt{32\\kappa}/\\omega_0$", "s"), (3, "E1: exact pendulum, 1st order", "^"),
                         (4, "K2: + 2nd order", "v"), (5, "energy-anchored: $E(\\theta_c)=16\\kappa$", "o")]:
        a.plot(kk, 100 * (rows[:, col] / rows[:, 1] - 1), marker=mk, label=lab)
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="$\\kappa/\\omega_0^2$", ylabel="$\\theta_c$ error (%)", title="(a) threshold")
    a.legend(fontsize=7)
    a = ax[1]
    ok = np.isfinite(rows[:, 10])
    for col, lab, mk in [(11, "$\\omega_0/\\kappa$ (paper)", "s"), (12, "E1", "^"), (13, "K2", "v"),
                         (14, "energy-anchored $\\omega(16\\kappa)/\\kappa$", "o"), (15, "exact Floquet at $E=16\\kappa$", "x")]:
        a.plot(kk[ok], 100 * (rows[ok, col] / rows[ok, 10] - 1), marker=mk, label=lab)
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="$\\kappa/\\omega_0^2$", ylabel="B theory / B fit $-$ 1 (%)", title="(b) slowing slope")
    a.legend(fontsize=7)
    a = ax[2]
    a.plot(kk, rows[:, 21] - rows[:, 17], "s-", label="calibrated cubic (paper) vs Q=6000")
    a.plot(kk, rows[:, 22] - rows[:, 20], "^-", label="E1 vs Q=192000")
    a.plot(kk, rows[:, 23] - rows[:, 20], "v-", label="K2 vs Q=192000")
    a.plot(kk, rows[:, 24] - rows[:, 17], "o--", label="energy-anchored vs Q=6000")
    a.plot(kk, rows[:, 24] - rows[:, 20], "o-", label="energy-anchored vs Q=192000")
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="$\\kappa/\\omega_0^2$", ylabel="prediction $-$ simulation (deg)", title="(c) release angle, start 1.186$\\theta_c$")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "figS6_offset_theory.png"), dpi=150)
    print("wrote data/offset_theory.csv, data/offset_theory.txt, figures/figS6_offset_theory.png")
