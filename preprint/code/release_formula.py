"""
release_formula.py -- an ANALYTIC release law for the damped self-trapped pair (see 06-release-formula.md).

The slow Hamiltonian of the draft (eq. 7):   H(z, phi) = (Lambda/2) z^2 + sqrt(1 - z^2) cos(phi).
The release criterion (eq. 9):               lobe area S(Lambda_r) = orbit area I0(Lambda0).

This script uses two closed forms derived in 06-release-formula.md:

  (A) orbit that starts from rest (z = 1):   I0(Lambda0) = pi - 2 E(k),   k = 2/Lambda0
      (E = complete elliptic integral of the 2nd kind, modulus k; SciPy's ellipe takes m = k^2)

  (B) separatrix lobe, 1 < Lambda <= 2:      S(Lambda) = 2 (alpha - sin alpha),  cos(alpha) = 2/Lambda - 1
      equivalently S = 4 arctan(sqrt(Lambda-1)) - 4 sqrt(Lambda-1)/Lambda

so the release condition becomes a Kepler-type equation for alpha_r:

      alpha_r - sin(alpha_r) = I0(Lambda0) / 2,      Lambda_r = 1 / cos^2(alpha_r / 2).

It then compares four ways of getting Lambda_r:
  exact      : solve the equation above with brentq (closed forms, no grid)
  calculator : Ramanujan's approximation for E(k), x = (3 I0)^(1/3), alpha = x + x^3/60 + x^5/1400
  leading    : Lambda_r = 1 + (3 pi / (8 Lambda0^2))^(2/3)        (large-Lambda0 limit)
  one-liner  : Lambda_r = 1 / cos^2( (3 pi)^(1/3) / (2 Lambda0^(2/3)) )  (same limit, better shape)
  threshold  : Lambda_r = 2 - (d/2)(ln(16/d) - 1),  d = Lambda0 - 2  (just above threshold)
with the grid-counting area code (adiabatic_theory.py) and the full damped simulations.

Pass 5 (draft v3): Lambda <-> angle now uses the parameter-free energy label of the draft,
    Lambda = E / (8 kappa),   E = total energy (spring included),   theta_E = arccos(1 - E/w0^2),
instead of the old calibrated Lambda = 2E/E(theta_c). Simulation dots: the Q = 48000 start scan
(data/offset_startscan_runs.csv, 8 slow phases, written by offset_theory.py). Lower bound
(Lambda_r -> 1) = the exact pitchfork E = 8 kappa, theta_E = 53.13 deg at kappa = 0.05 w0^2.

Outputs: data/release_formula.csv, data/release_formula.txt, figures/figS5_release_formula.png
Run: python release_formula.py   (about 1 minute; the grid-area code is the slow part)
"""
import os
import numpy as np
from scipy.special import ellipe
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import adiabatic_theory as at

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")

K_RATIO = 0.05                     # kappa / w0^2 used in section 4.5
tab = np.loadtxt(os.path.join(DATA, "threshold_vs_coupling.csv"), delimiter=",", skiprows=1)
THETA_C = {round(r[0], 4): r[1] for r in tab}[K_RATIO]     # simulated threshold, 75.88 deg


# ---------- step 1: the two closed-form areas ----------
def orbit_area(L0):
    """Area of the orbit that starts from rest (z = 1): I0 = pi - 2 E(k), k = 2/L0 (needs L0 >= 2)."""
    k = 2.0 / L0
    return np.pi - 2.0 * ellipe(k**2)          # scipy's ellipe(m) uses m = k^2


def lobe_area(L):
    """Area of the trapped lobe for 1 <= L <= 2: S = 2 (alpha - sin alpha), cos alpha = 2/L - 1."""
    alpha = np.arccos(2.0 / L - 1.0)
    return 2.0 * (alpha - np.sin(alpha))


# ---------- step 2: the release Lambda, four ways ----------
def release_exact(L0):
    """Solve alpha - sin(alpha) = I0/2 for alpha in (0, pi/2], then Lambda_r = 1/cos^2(alpha/2)."""
    m = orbit_area(L0) / 2.0
    alpha = brentq(lambda a: a - np.sin(a) - m, 1e-12, np.pi / 2 + 1e-12)
    return 1.0 / np.cos(alpha / 2) ** 2


def orbit_area_ramanujan(L0):
    """Calculator version of I0: Ramanujan's ellipse-perimeter formula for E(k) (error < 4e-4)."""
    kp = np.sqrt(1.0 - 4.0 / L0**2)            # k' = sqrt(1 - k^2)
    h = ((1.0 - kp) / (1.0 + kp)) ** 2
    E = (np.pi / 4) * (1.0 + kp) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
    return np.pi - 2.0 * E


def release_calculator(L0):
    """No root-finding: invert alpha - sin(alpha) = m by its series, alpha = x + x^3/60 + x^5/1400, x = (6m)^(1/3)."""
    x = (3.0 * orbit_area_ramanujan(L0)) ** (1.0 / 3.0)     # 6m = 3 I0
    alpha = x + x**3 / 60.0 + x**5 / 1400.0
    return 1.0 / np.cos(alpha / 2) ** 2


def release_leading(L0):
    """Large-Lambda0 limit: I0 ~ pi/L0^2 and S ~ (8/3)(L - 1)^(3/2)."""
    return 1.0 + (3.0 * np.pi / (8.0 * L0**2)) ** (2.0 / 3.0)


def release_oneliner(L0):
    """Same limit but keeping the exact shape of the lobe: alpha = (3 pi)^(1/3) L0^(-2/3), Lambda_r = 1/cos^2(alpha/2)."""
    alpha = (3.0 * np.pi) ** (1.0 / 3.0) * L0 ** (-2.0 / 3.0)
    return 1.0 / np.cos(alpha / 2) ** 2


def release_threshold(L0):
    """Just above threshold (L0 = 2 + d, small d): I0 ~ pi-2 - (d/2)(ln(16/d) - 1) and S'(2) = 1."""
    d = L0 - 2.0
    return 2.0 - 0.5 * d * (np.log(16.0 / d) - 1.0)


# ---------- step 3: Lambda <-> angle (draft v3, eq. 9: the energy label) ----------
def Lambda_from_angle(theta_deg):
    """Start from rest at theta_deg: Lambda0 = E/(8 kappa), E = (1 - cos th) + k th^2/2 (units w0^2)."""
    th = np.radians(theta_deg)
    return ((1 - np.cos(th)) + 0.5 * K_RATIO * th**2) / (8 * K_RATIO)


def angle_from_Lambda(L):
    """theta_E of the energy E = 8 kappa Lambda (eq. 5): theta_E = arccos(1 - 8 k Lambda)."""
    return np.degrees(np.arccos(1 - 8 * K_RATIO * L))


def sympy_checks():
    """Optional symbolic checks of the series used in 06-release-formula.md (skipped if SymPy is missing)."""
    try:
        import sympy as sp
    except ImportError:
        return ["SymPy not installed: symbolic checks skipped (pip install sympy)."]
    out = ["SymPy checks:"]
    L, eps, k, x, z = sp.symbols("Lambda epsilon k x z", positive=True)
    S = 4 * sp.atan(sp.sqrt(L - 1)) - 4 * sp.sqrt(L - 1) / L
    al = sp.acos(2 / L - 1)
    out.append(f"  S(1+eps) = {sp.series(S.subs(L, 1 + eps), eps, 0, 4)}")
    out.append(f"  2(alpha - sin alpha) - S at Lambda = 1.37: {sp.N((2*(al - sp.sin(al)) - S).subs(L, 1.37)):.2e}")
    out.append(f"  dS/dLambda at Lambda = 2: {sp.simplify(sp.diff(S, L).subs(L, 2))}")
    # S as the original z-integral  2 * int_0^zmax arccos[(1 - L z^2/2)/sqrt(1 - z^2)] dz, checked by quadrature
    Lv = sp.Rational(29, 20)
    zmax = 2 * sp.sqrt(Lv - 1) / Lv
    f = sp.acos((1 - Lv * z**2 / 2) / sp.sqrt(1 - z**2))
    out.append(f"  z-integral at Lambda = 1.45: {sp.N(2 * sp.Integral(f, (z, 0, zmax)), 12)}  closed form "
               f"{sp.N(S.subs(L, Lv), 12)}")
    I0 = sp.pi - 2 * sp.elliptic_e(k**2)           # SymPy's elliptic_e also takes m = k^2
    out.append(f"  I0(k) = {sp.series(I0, k, 0, 9)}")
    c3, c5, c7 = sp.symbols("c3 c5 c7")
    a = x + c3 * x**3 + c5 * x**5 + c7 * x**7
    e = sp.series(a - sp.sin(a) - x**3 / 6, x, 0, 10).removeO()
    out.append(f"  inverse of alpha - sin(alpha) = x^3/6: {sp.solve([e.coeff(x, 5), e.coeff(x, 7), e.coeff(x, 9)], [c3, c5, c7])}")
    return out


if __name__ == "__main__":
    # --- checks of the closed forms against the grid code of adiabatic_theory.py ---
    lines = []
    lines.append("Closed-form areas vs grid counting (adiabatic_theory.py, 1500 x 1500 cells):")
    for L in [1.1, 1.3, 1.45, 1.7, 2.0]:
        lines.append(f"  lobe  Lambda = {L:4.2f}: closed form {lobe_area(L):.5f}   grid {at.lobe_area(L):.5f}")
    for L0 in [2.1, 2.645, 3.5, 5.29]:
        lines.append(f"  orbit Lambda0 = {L0:5.3f}: closed form {orbit_area(L0):.5f}   grid {at.area_above(L0 / 2, L0):.5f}")
    lines += sympy_checks()
    lines.append(f"  self-check: S(2) = {lobe_area(2.0):.6f} = I0(2) = {orbit_area(2.0):.6f} = pi - 2 = {np.pi - 2:.6f}")

    # --- simulation data (mean and std of theta_E@50 over the 8 Q values per start) ---
    sim = np.loadtxt(os.path.join(DATA, "offset_startscan_runs.csv"), delimiter=",", skiprows=1)
    sim = sim[:, [0, 1, 2]]                     # start_deg, phase_index, theta_E50 (Q = 48000)
    starts_sim = np.unique(sim[:, 0])
    sim_mean = {s: sim[sim[:, 0] == s, 2].mean() for s in starts_sim}
    sim_std = {s: sim[sim[:, 0] == s, 2].std() for s in starts_sim}

    # --- table for the starts of the draft (+150, 180 deg which have no simulation) ---
    starts = [78, 80, 85, 90, 95, 100, 110, 120, 150, 180]
    rows = []
    for s in starts:
        L0 = Lambda_from_angle(s)
        Lg, _ = at.release_Lambda(L0)                       # grid-area criterion (the draft's numbers)
        Le, Lc, Ll = release_exact(L0), release_calculator(L0), release_leading(L0)
        Lt, Lo = release_threshold(L0), release_oneliner(L0)
        th = [angle_from_Lambda(x) for x in (Lg, Le, Lc, Ll, Lt)]
        ts = sim_mean.get(s, np.nan)
        rows.append([s, L0, orbit_area(L0), Lg, Le, Lc, Ll, Lt] + th + [ts, sim_std.get(s, np.nan),
                    Lo, angle_from_Lambda(Lo)])
    rows = np.array(rows)
    header = ("start_deg,Lambda0,I0_closed,Lambda_r_grid,Lambda_r_exact,Lambda_r_calculator,Lambda_r_leading,"
              "Lambda_r_threshold,thetaE_grid_deg,thetaE_exact_deg,thetaE_calculator_deg,thetaE_leading_deg,"
              "thetaE_threshold_deg,thetaE_sim_mean_deg,thetaE_sim_std_deg,Lambda_r_oneliner,thetaE_oneliner_deg")
    np.savetxt(os.path.join(DATA, "release_formula.csv"), rows, delimiter=",", header=header,
               comments="", fmt="%.5f")

    lines.append("")
    lines.append(f"Release angle theta_E (deg), energy label Lambda = E/(8 kappa), kappa = {K_RATIO} w0^2; sim = Q 48000, 8 slow phases")
    lines.append(" start  Lambda0 | grid    exact   calc    leading  thresh | sim (mean +- std) | exact-grid  calc-exact  lead-exact  1line-exact  sim-exact")
    for r in rows:
        lines.append(f" {r[0]:5.0f}  {r[1]:6.3f}  | {r[8]:6.2f}  {r[9]:6.2f}  {r[10]:6.2f}  {r[11]:6.2f}   {r[12]:6.2f} |"
                     f" {r[13]:6.2f} +- {r[14]:4.2f}    | {r[9]-r[8]:+7.3f}     {r[10]-r[9]:+7.3f}     "
                     f"{r[11]-r[9]:+7.2f}     {r[16]-r[9]:+7.2f}     {r[13]-r[9]:+6.2f}")
    lines.append(f"Lambda_r -> 1 (start -> infinity): theta_E -> {angle_from_Lambda(1.0):.2f} deg (lower bound = pitchfork E = 8 kappa)")
    lines.append(f"max |grid - exact| over the tabulated starts: {np.max(np.abs(rows[:, 8] - rows[:, 9])):.4f} deg")
    lines.append(f"Lambda0 = 20 (deep-start check): Lambda_r - 1 exact {release_exact(20.0) - 1:.4f}, leading {release_leading(20.0) - 1:.4f}")

    # --- dense curve for the figure, and the worst errors over 78..180 deg ---
    sd = np.union1d(np.linspace(75.95, 180, 300), [78.0])
    L0d = Lambda_from_angle(sd)
    te = angle_from_Lambda(np.array([release_exact(x) for x in L0d]))
    tc = angle_from_Lambda(np.array([release_calculator(x) for x in L0d]))
    tl = angle_from_Lambda(release_leading(L0d))
    tt = angle_from_Lambda(np.clip(release_threshold(L0d), 0, None))
    to = angle_from_Lambda(release_oneliner(L0d))
    m78 = sd >= 78
    lines.append("")
    lines.append(f"max |calculator - exact| over starts 78-180 deg: {np.max(np.abs(tc - te)[m78]):.3f} deg")
    lines.append(f"max |leading - exact|    over starts 78-180 deg: {np.max(np.abs(tl - te)[m78]):.2f} deg")
    lines.append(f"max |one-liner - exact|  over starts 78-180 deg: {np.max(np.abs(to - te)[m78]):.2f} deg")
    for name, tf in (("leading", tl), ("one-liner", to)):
        for lim in (0.5, 1.0):
            ok = sd[np.abs(tf - te) < lim]
            lines.append(f"{name} formula within {lim} deg of exact for starts >= {ok.min():.0f} deg")
    bad = np.where(np.abs(tt - te) >= 0.5)[0]            # first start where it fails (it re-crosses near 180 deg by chance)
    lines.append(f"threshold formula within 0.5 deg of exact from threshold up to {sd[bad[0] - 1]:.1f} deg (theta_c = {THETA_C:.2f})")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(DATA, "release_formula.txt"), "w") as f:
        f.write(txt + "\n")

    # --- figure S5 ---
    blue, orange, aqua, yellow = "#257de0", "#f47230", "#00b894", "#f2a600"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    a = ax[0]
    a.plot(sd, te, color=blue, lw=2, label="exact closed form (Kepler eq.)")
    a.plot(sd, tc, color=aqua, lw=2, ls="--", label="calculator recipe")
    a.plot(sd, tl, color=orange, lw=2, ls="-.", label=r"leading: $\Lambda_r=1+(3\pi/8\Lambda_0^2)^{2/3}$")
    a.plot(sd, to, color=yellow, lw=2, ls="-",
           label=r"one-liner: $\Lambda_r=\sec^2[(3\pi)^{1/3}/2\Lambda_0^{2/3}]$")
    a.plot(sd[sd < 80], tt[sd < 80], color="#ee7fac", lw=2.5, ls=":", label="near-threshold (log) formula")
    a.plot(rows[:, 0], rows[:, 8], "s", ms=8, mfc="none", mec="#666666", label="grid-area criterion (draft)")
    ok = ~np.isnan(rows[:, 13])
    a.errorbar(rows[ok, 0], rows[ok, 13], yerr=rows[ok, 14], fmt="o", ms=8, color="#191919",
               capsize=3, label=r"full damped simulation, $Q$ = 48 000")
    a.axhline(angle_from_Lambda(1.0), color="#666666", lw=1, ls=":")
    a.text(178, angle_from_Lambda(1.0) + 0.4, r"$\Lambda_r\to1$", ha="right", color="#666666")
    a.set_xlabel(r"start angle $\theta_0$ (deg)")
    a.set_ylabel(r"release angle $\theta_E$ (deg)")
    a.set_title(r"(a) release law, $\kappa=0.05\,\omega_0^2$, $\Lambda=E/(8\kappa)$")
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.25)
    b = ax[1]
    b.plot(sd[m78], (tc - te)[m78], color=aqua, lw=2, ls="--", label="calculator - exact")
    b.plot(sd[m78], (tl - te)[m78], color=orange, lw=2, ls="-.", label="leading - exact")
    b.plot(sd[m78], (to - te)[m78], color=yellow, lw=2, label="one-liner - exact")
    b.plot(rows[:, 0], rows[:, 8] - rows[:, 9], "s", ms=8, mfc="none", mec="#666666", label="grid - exact")
    b.plot(rows[ok, 0], rows[ok, 13] - rows[ok, 9], "o", ms=8, color="#191919", label="simulation - exact")
    b.axhline(0, color="#999999", lw=1)
    b.set_xlabel(r"start angle $\theta_0$ (deg)")
    b.set_ylabel("difference (deg)")
    b.set_title("(b) errors")
    b.legend(fontsize=8, frameon=False)
    b.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "figS5_release_formula.png"), dpi=150)
    print("saved data/release_formula.csv, data/release_formula.txt, figures/figS5_release_formula.png")
