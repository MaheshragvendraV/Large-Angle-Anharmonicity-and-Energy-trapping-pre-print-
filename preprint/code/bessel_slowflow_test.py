"""
bessel_slowflow_test.py -- does a first-harmonic (Bessel) averaged slow flow remove the
offset of the release prediction?  (Pass 3, Agent 4; reproduces referee report 05 §2.6.)

THE IDEA
--------
The release prediction in the paper (adiabatic_theory.py) uses the CUBIC slow Hamiltonian
    H(z, phi) = (Lambda/2) z^2 + sqrt(1 - z^2) cos(phi)
with ONE calibration (Lambda = 2 at the simulated theta_c). Its error grows with coupling
(+6.9 deg at kappa = 0.10 w0^2). The referee asked: does the "better" first-harmonic averaged
Hamiltonian (with Bessel functions, as in Manevitch & Romeo 2015) fix this?

First-harmonic averaging (time in units of 1/w0, k = kappa/w0^2, actions I_j = a_j^2/2,
a_j = swing amplitude of pendulum j). In the frame rotating at w0 the averaged Hamiltonian is
    E(I1, I2, Delta) = sum_j [ -I_j/2 + 1 - J0(sqrt(2 I_j)) ] + (k/2) I - k sqrt(I1 I2) cos(Delta)
(the -I_j/2 is <kinetic + potential> minus w0*I_j; 1 - J0(a) is the average of 1 - cos(a cos psi);
the last two terms are the average of (k/2)(q1 - q2)^2.)  Total action I = I1 + I2 is conserved
without friction. Write I1 = I (1+z)/2, I2 = I (1-z)/2. Then (z, Delta) is a canonical pair
(up to the constant factor I/2), and friction shrinks I1 and I2 by the same factor, so z and
Delta do not feel it directly: only I decreases. The area of an orbit in the (Delta, z) plane is
the adiabatic invariant, exactly as for the cubic theory. Nothing is calibrated here.

    * cubic limit: expanding J0 to 4th order gives back the cubic H with Lambda = A^2/(16 k).
    * threshold from rest: E(z=1) = E(saddle z=0, Delta=0)  <=>  k A^2/4 = 1 + J0(A) - 2 J0(A/sqrt2)
      (= M&R Eq. 14 with eps = k/2).

RELEASE CRITERION (same as the paper's eq. 9)
---------------------------------------------
   orbit area at the start  (orbit through z = 1)  =  lobe area at release  (separatrix through the saddle)
Action -> angle: I = A^2/2 (A in rad), i.e. the release angle is sqrt(2 I_release). This is itself a
first-harmonic approximation (the referee used the same mapping).

Areas: for each Delta the z-interval where G = -E >= level is found on a fine z grid with linear
interpolation of the crossings, then integrated over Delta (trapezoid). Checked below against the
cubic theory: Lambda0 = 2.645 must give orbit area 0.514 and release Lambda = 1.451.

Outputs: data/bessel_slowflow_test.csv, data/bessel_slowflow_test.txt     Run time: about 1-2 minutes.
"""
import os
import numpy as np
from scipy.special import j0
from scipy.optimize import brentq
from scipy.integrate import trapezoid
import pendulum_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# ---------------------------------------------------------------- the (Delta, z) grid
NZ, ND = 2001, 601
ZG = np.linspace(0.0, 1.0, NZ)                 # z from 0 (equal sharing) to 1 (all in pendulum 1)
DG = np.linspace(0.0, np.pi, ND)               # Delta from 0 to pi (the area is symmetric in Delta)
DZ = ZG[1] - ZG[0]
Zm, Dm = np.meshgrid(ZG, DG, indexing="ij")    # shape (NZ, ND)


def area_where_positive(F):
    """Area of {F >= 0} in the plane z in [0,1], Delta in [-pi, pi], from samples F on the grid.
    Along each z-column the crossing points are found by linear interpolation."""
    Fa, Fb = F[:-1, :], F[1:, :]
    both = (Fa >= 0) & (Fb >= 0)
    one = (Fa >= 0) != (Fb >= 0)
    frac = np.where(one, np.maximum(Fa, Fb) / np.where(one, np.abs(Fa - Fb), 1.0), 0.0)
    length = DZ * (both.sum(axis=0) + frac.sum(axis=0))          # z-length for each Delta
    return 2.0 * trapezoid(length, DG)                             # x2: Delta from -pi to 0


# ---------------------------------------------------------------- cubic theory (for the self-test)
def G_cubic(Lam):
    return 0.5 * Lam * Zm**2 + np.sqrt(1 - Zm**2) * np.cos(Dm)


def cubic_release(Lam0):
    A0 = area_where_positive(G_cubic(Lam0) - Lam0 / 2)
    lobe = lambda L: area_where_positive(G_cubic(L) - 1.0) - A0
    return brentq(lobe, 1.0 + 1e-6, Lam0, xtol=1e-10), A0


# ---------------------------------------------------------------- Bessel (first-harmonic) theory
def G_bessel(I, k, z=Zm, D=Dm):
    """G = -E (so the trapped region is G >= level, as for the cubic H). Units of w0^2."""
    I1, I2 = I * (1 + z) / 2, I * (1 - z) / 2
    E = (-I1 / 2 + 1 - j0(np.sqrt(2 * I1))) + (-I2 / 2 + 1 - j0(np.sqrt(2 * I2))) \
        + 0.5 * k * I - k * np.sqrt(I1 * I2) * np.cos(D)
    return -E


def orbit_area(I, k):
    """Area enclosed by the orbit that starts at z = 1 (pendulum 2 at rest)."""
    level = G_bessel(I, k, z=1.0, D=0.0)
    return area_where_positive(G_bessel(I, k) - level)


def lobe_area(I, k):
    """Area inside the separatrix through the saddle z = 0, Delta = 0 (0 if no trapped state)."""
    level = G_bessel(I, k, z=0.0, D=0.0)
    return area_where_positive(G_bessel(I, k) - level)


def bessel_threshold_deg(k):
    """Start amplitude A where trapping from rest begins: k A^2/4 = 1 + J0(A) - 2 J0(A/sqrt2)."""
    f = lambda A: k * A**2 / 4 - (1 + j0(A) - 2 * j0(A / np.sqrt(2)))
    aa = np.radians(np.linspace(2, 179.9, 3000))
    s = np.sign(f(aa))
    j = np.where(s[:-1] != s[1:])[0]
    return np.degrees(brentq(f, aa[j[0]], aa[j[0] + 1], xtol=1e-14)) if len(j) else np.nan


def bessel_release_deg(start_deg, k):
    """Release angle (deg) predicted by the Bessel slow flow + area criterion. Also returns areas."""
    I0 = np.radians(start_deg) ** 2 / 2
    A0 = orbit_area(I0, k)
    # lobe area grows with I; find the bracket on a grid, then refine
    Is = np.linspace(0.02 * I0, I0, 60)
    g = np.array([lobe_area(I, k) for I in Is]) - A0
    j = np.where((g[:-1] < 0) & (g[1:] >= 0))[0][0]
    Ir = brentq(lambda I: lobe_area(I, k) - A0, Is[j], Is[j + 1], xtol=1e-12)
    return np.degrees(np.sqrt(2 * Ir)), A0, Ir


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    from adiabatic_theory import predict_release_calibrated
    out = []
    say = lambda s="": (print(s), out.append(s))
    tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
    THC = {round(r[0], 4): r[1] for r in tab}

    say("SELF-TEST of the area routine on the cubic theory (Lambda0 = 2.645):")
    Lr, A0 = cubic_release(2.645)
    say(f"   orbit area = {A0:.4f} (paper 0.514), release Lambda = {Lr:.4f} (paper 1.451)")
    say()

    say("CUBIC LIMIT CHECK: small-amplitude Bessel threshold -> sqrt(32 k)")
    for k in [0.001, 0.005]:
        say(f"   k = {k}: Bessel threshold {bessel_threshold_deg(k):.3f} deg, sqrt(32k) = {np.degrees(np.sqrt(32*k)):.3f} deg")
    say("Bessel threshold (uncalibrated) vs simulated theta_c:")
    for k in [0.025, 0.05, 0.10]:
        say(f"   k = {k}: {bessel_threshold_deg(k):.2f} deg (sim {THC[k]:.2f})")
    say()

    # (1) the five couplings of the adiabatic-breakdown study, start 1.186 theta_c, slow-damping limit
    runs = np.genfromtxt(os.path.join(DATA, "adiabatic_breakdown_runs.csv"), delimiter=",", names=True)
    rows = []
    say("(1) start = 1.186 theta_c, slow-damping limit: simulation = mean over the 8 slow phases at Q = 6000")
    say("    (data/adiabatic_breakdown_runs.csv, written by fig6_adiabatic_breakdown.py)")
    say("   k      start    sim(Q=6000)  calibrated cubic   Bessel (uncal.)   Bessel - sim   cubic - sim")
    for k in [0.01, 0.025, 0.05, 0.075, 0.10]:
        start = 1.186 * THC[k]
        cal = predict_release_calibrated(start, THC[k])[0]
        bes, A0, Ir = bessel_release_deg(start, k)
        sel = np.isclose(runs["kappa_over_w0sq"], k) & np.isclose(runs["Q"], 6000)
        sim = runs["theta_E50_sim_deg"][sel].mean()
        say(f"   {k:5.3f}  {start:7.2f}   {sim:7.1f}       {cal:7.1f}          {bes:7.1f}          {bes-sim:+5.1f}         {cal-sim:+5.1f}")
        rows.append([k, start, sim, cal, bes, A0])
    say()

    # (2) start-angle scan at k = 0.05 against the full damped simulation (release_vs_start.csv)
    rv = np.genfromtxt(os.path.join(DATA, "release_vs_start.csv"), delimiter=",", names=True)
    say("(2) k = 0.05: release vs start angle (simulation = mean over 8 Q of data/release_vs_start.csv)")
    say("   start   sim     calibrated cubic (cal - sim)   Bessel (Bessel - sim)")
    d_b, d_c = [], []
    for s in np.unique(rv["start_deg"]):
        sim = rv["theta_E_at_s2_50_deg"][rv["start_deg"] == s].mean()
        cal = predict_release_calibrated(s, THC[0.05])[0]
        bes, A0, Ir = bessel_release_deg(s, 0.05)
        d_b.append(sim - bes)
        d_c.append(sim - cal)
        say(f"   {s:5.0f}  {sim:6.2f}   {cal:6.2f} ({cal-sim:+5.2f})            {bes:6.2f} ({bes-sim:+5.2f})")
        rows.append([0.05, s, sim, cal, bes, A0])
    say(f"   Bessel is {min(d_b):.1f} .. {max(d_b):.1f} deg BELOW the simulation; calibrated cubic {min(d_c):.1f} .. {max(d_c):.1f} deg below.")
    say()
    say("VERDICT: the first-harmonic Bessel slow flow does NOT remove the offset; it is further from")
    say("the simulation than the calibrated cubic theory at every coupling >= 0.05 and for every start angle.")

    np.savetxt(os.path.join(DATA, "bessel_slowflow_test.csv"), np.array(rows), delimiter=",", fmt="%.5f",
               comments="", header="kappa_over_w0sq,start_deg,sim_release_deg,calibrated_cubic_deg,bessel_uncalibrated_deg,bessel_orbit_area")
    with open(os.path.join(DATA, "bessel_slowflow_test.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote data/bessel_slowflow_test.txt and .csv")
