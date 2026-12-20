"""
adiabatic_theory.py -- the averaged ("dimer") theory of the release, shared by
fig5_trapped_orbit.py, fig6_adiabatic_breakdown.py and fig7_release_phase.py.

Slow variables: z = imbalance (z = 1: all energy in pendulum 1), phi = phase difference.
    H(z, phi) = (Lambda/2) z^2 + sqrt(1 - z^2) cos(phi),    Lambda proportional to the energy.
 - trapping from rest (z = 1) happens for Lambda > 2   (that is theta_c)
 - the trapped state itself disappears at Lambda = 1  (the pitchfork)
 - friction lowers Lambda slowly; the AREA of the trapped orbit in the (phi, z) plane stays
   constant (adiabatic invariant); the trap opens when the separatrix lobe has shrunk to that area.

Areas are measured by counting grid cells (a 1500 x 1500 grid; accurate to about 1e-3).
"""
import numpy as np
from scipy.optimize import brentq
import pendulum_model as pm


def H(z, phi, Lam):
    return 0.5 * Lam * z**2 + np.sqrt(1 - z**2) * np.cos(phi)


NZ, NPHI = 1500, 1500
_zg = (np.arange(NZ) + 0.5) / NZ                          # z in (0, 1)
_pg = -np.pi + 2 * np.pi * (np.arange(NPHI) + 0.5) / NPHI
Z, P = np.meshgrid(_zg, _pg, indexing="ij")
CELL = (1.0 / NZ) * (2 * np.pi / NPHI)


def area_above(level, Lam):
    """Area of {z > 0, H >= level} in the (phi, z) plane (the region around the trapped centre)."""
    return np.count_nonzero(H(Z, P, Lam) >= level) * CELL


def lobe_area(Lam):
    """Area inside the separatrix through the saddle (z = 0, phi = 0), where H = 1."""
    return area_above(1.0, Lam)


def release_Lambda(Lam0):
    """Lambda at which the lobe has shrunk to the area of the orbit that started at z = 1.
    Returns (Lambda_release, orbit area)."""
    A0 = area_above(Lam0 / 2, Lam0)                       # orbit through z = 1 has H = Lambda0/2
    return brentq(lambda L: lobe_area(L) - A0, 1.0 + 1e-9, Lam0), A0


def predict_release_calibrated(start_deg, theta_c_deg):
    """Calibrated version: Lambda = 2 E / E(theta_c), with theta_c the SIMULATED threshold.
    Returns (release angle theta_E in deg, Lambda0, orbit area, Lambda_release)."""
    Ec = pm.W0**2 * (1 - np.cos(np.radians(theta_c_deg)))
    E0 = pm.W0**2 * (1 - np.cos(np.radians(start_deg)))
    L0 = 2 * E0 / Ec
    Lr, A0 = release_Lambda(L0)
    return pm.equivalent_amplitude_deg(Ec * Lr / 2), L0, A0, Lr


def predict_release_pure(start_deg, k_ratio):
    """Pure cubic version: Lambda = theta^2 / (16 k), theta = energy-equivalent amplitude (rad)."""
    L0 = np.radians(start_deg) ** 2 / (16 * k_ratio)
    Lr, A0 = release_Lambda(L0)
    return np.degrees(np.radians(start_deg) * np.sqrt(Lr / L0)), L0, A0, Lr


# ---------------------------------------------------------------- Pass 5: the energy label (draft v3)
# Draft v3 uses ONE convention: Lambda = E / (8 kappa), E = TOTAL energy (spring included), the same E
# that defines theta_E (eq. 5). Its anchor Lambda = 1 <=> E = 8 kappa is the exact pitchfork (Lame band
# edge, 07-offset-explanation.md). The areas are the closed forms of 06-release-formula.md (no grid):
#     orbit from rest  I0 = pi - 2 E(k),  k = 2/Lambda0          (SciPy's ellipe takes m = k^2)
#     lobe             S  = 2 (alpha - sin alpha),  cos alpha = 2/Lambda - 1
#     release          alpha_r - sin alpha_r = I0/2,  Lambda_r = 1 / cos^2(alpha_r / 2)     (eq. 13)
# The calibrated functions above are kept ONLY for the bookkeeping test of appendix B4(i) and for the
# old Pass 2-4 numbers; no figure of draft v3 uses them any more.
from scipy.special import ellipe as _ellipe


def orbit_area_closed(L0):
    """I0 = pi - 2 E(k), k = 2/Lambda0 (Lambda0 >= 2)."""
    return np.pi - 2.0 * _ellipe((2.0 / L0) ** 2)


def lobe_area_closed(L):
    """S = 2 (alpha - sin alpha), cos alpha = 2/Lambda - 1 (Lambda >= 1)."""
    a = np.arccos(2.0 / L - 1.0)
    return 2.0 * (a - np.sin(a))


def release_Lambda_closed(L0):
    """Kepler-type release equation (13): returns Lambda_r."""
    m = orbit_area_closed(L0) / 2.0
    a = brentq(lambda x: x - np.sin(x) - m, 1e-12, np.pi / 2 + 1e-12)
    return 1.0 / np.cos(a / 2) ** 2


def total_start_energy(start_deg, k_ratio):
    """Total energy (units w0^2) of a start from rest, pendulum 1 at start_deg, pendulum 2 at 0."""
    th = np.radians(start_deg)
    return (1 - np.cos(th)) + 0.5 * k_ratio * th**2


def predict_release_energy(start_deg, k_ratio):
    """Parameter-free prediction of draft v3: Lambda = E/(8 kappa), eqs. (9), (12), (13).
    Returns (release angle theta_E in deg, Lambda0, orbit area I0, Lambda_release)."""
    L0 = total_start_energy(start_deg, k_ratio) / (8 * k_ratio)
    Lr = release_Lambda_closed(L0)
    th = np.degrees(np.arccos(1 - 8 * k_ratio * Lr))
    return th, L0, orbit_area_closed(L0), Lr
