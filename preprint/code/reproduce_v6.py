"""reproduce_v6.py -- recompute every main number in preprint v6, from scratch.

Run:  python3 reproduce_v6.py          (about 1-2 minutes)
      python3 reproduce_v6.py --long   (also re-runs one slow-damping row of Table 2, a few minutes more)

Each section prints the numbers that appear in the paper, next to the paper's value.
Sections follow the study notes (S1 ... S8). Needs only numpy and scipy.
"""
import sys
import numpy as np
from scipy.special import ellipk, ellipe, j0
from scipy.optimize import brentq
from scipy.integrate import quad, solve_ivp

g, L = 9.81, 1.0
w0 = np.sqrt(g / L)            # small-swing angular frequency, 3.132 1/s
T0 = 2 * np.pi / w0            # small-swing period, 2.006 s
K05 = 0.05                     # our standard coupling, kappa = 0.05 w0^2


def show(label, mine, paper=None, fmt="{:.4f}"):
    mine = float(np.squeeze(mine))
    s = f"  {label:<52s} {fmt.format(mine):>12s}"
    if paper is not None:
        s += f"   paper: {paper}"
    print(s)


# ---------------------------------------------------------------- S1 single pendulum
print("\nS1  Single pendulum")
show("w0 (1/s)", w0, "3.132", "{:.3f}")
show("T0 (s)", T0, "2.006", "{:.3f}")


def period_ratio(th_deg):
    """Exact T/T0 = 1/AGM(1, cos(theta0/2)) -- notes eq. (1.6)."""
    a, b = 1.0, np.cos(np.radians(th_deg) / 2)
    for _ in range(30):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return 1 / a


for th, p in [(10, "1.002"), (30, "1.017"), (60, "1.073"), (90, "1.180"), (120, "1.373"), (160, "2.008"), (179, "3.901")]:
    show(f"T/T0 at {th} deg (AGM)", period_ratio(th), p, "{:.3f}")
    # cross-check AGM against the elliptic integral form 2K(k^2)/pi
    assert abs(period_ratio(th) - 2 * ellipk(np.sin(np.radians(th) / 2) ** 2) / np.pi) < 1e-12
th = np.radians(90)
show("series 1 + t^2/16 + 11 t^4/3072 at 90 deg", 1 + th**2 / 16 + 11 * th**4 / 3072, "(good below ~120 deg)", "{:.3f}")
th = np.radians(179)
show("log law (2/pi) ln[8/(pi - t)] at 179 deg", 2 / np.pi * np.log(8 / (np.pi - th)), "3.901 (exact)", "{:.3f}")


def action(E):
    """Exact pendulum action I(E) per unit m L^2 -- notes eq. (1.9). scipy uses parameter m = k^2."""
    m = np.clip(E / (2 * w0**2), 0, 1 - 1e-15)
    return 8 * w0 / np.pi * (ellipe(m) - (1 - m) * ellipk(m))


def action_deg(th_deg):
    return action(w0**2 * (1 - np.cos(np.radians(th_deg))))


# check dE/dI = omega (frequency) at 90 deg
E = w0**2 * (1 - np.cos(np.radians(90))); dE = 1e-6
show("dE/dI at 90 deg divided by w0", dE / (action(E + dE) - action(E)) / w0, "= T0/T = 1/1.180 = 0.847", "{:.4f}")

# ---------------------------------------------------------------- S2 coupled model, linear exchange
print("\nS2  Two coupled pendulums, small swings")
kap = K05 * w0**2
w1, w2 = w0, np.sqrt(w0**2 + 2 * kap)
dw = w2 - w1
show("in-phase w1, anti-phase w2 (1/s)", w2, f"w1 = {w1:.4f}", "{:.4f}")
show("Delta omega (1/s)", dw, None, "{:.5f}")
show("t_swap = pi / Delta omega (s)", np.pi / dw, "20.55", "{:.2f}")
show("Delta omega / w0 at kappa = 0.1 w0^2", np.sqrt(1 + 0.2) - 1, "< 0.1", "{:.4f}")


# ---------------------------------------------------------------- S3 RK4 solver (vectorised over many starts)
def rk4_coupled(th0, k, t_end, gam=0.0, steps_per_T0=400, record=None):
    """Integrate eq. (2.1) for an array of release angles th0 (rad) at once.
    record(t, th1, th2, v1, v2) is called after every step if given. Returns final state."""
    kp = k * w0**2
    th0 = np.atleast_1d(np.asarray(th0, float))
    y = np.zeros((4, th0.size)); y[0] = th0
    h = T0 / steps_per_T0
    n = int(np.ceil(t_end / h))

    def f(s):
        a, b, va, vb = s
        return np.array([va, vb,
                         -w0**2 * np.sin(a) - kp * (a - b) - gam * va,
                         -w0**2 * np.sin(b) - kp * (b - a) - gam * vb])
    t = 0.0
    for _ in range(n):
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
        if record is not None:
            record(t, *y)
    return y


def energies(a, b, va, vb, k):
    kp = k * w0**2
    E1 = 0.5 * va**2 + w0**2 * (1 - np.cos(a))
    E2 = 0.5 * vb**2 + w0**2 * (1 - np.cos(b))
    Es = 0.5 * kp * (a - b) ** 2
    return E1, E2, Es


def max_transfer(th_deg, k, steps_per_T0=400):
    """M(theta0): largest share of energy in pendulum 2 within 8 linear swap times -- notes S2.4."""
    dwk = w0 * (np.sqrt(1 + 2 * k) - 1)
    M = np.zeros(np.size(th_deg))

    def rec(t, a, b, va, vb):
        E1, E2, Es = energies(a, b, va, vb, k)
        np.maximum(M, E2 / (E1 + E2 + Es), out=M)
    rk4_coupled(np.radians(th_deg), k, 8 * np.pi / dwk, steps_per_T0=steps_per_T0, record=rec)
    return M


print("\nS3  Numerical method")
# 4th-order check: single-pendulum period error at 90 deg, h and h/2 (use the coupled solver with kappa=0)
def rk4_period(th_deg, spT):
    h = T0 / spT; y = np.array([np.radians(th_deg), 0.0]); t = 0.0
    f = lambda s: np.array([s[1], -w0**2 * np.sin(s[0])])
    while True:
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        yn = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if y[0] > 0 and yn[0] <= 0:      # first downward zero crossing = quarter period
            # refine crossing by bisection on the step length
            lo, hi = 0.0, h
            for _ in range(60):
                mid = (lo + hi) / 2
                k1 = f(y); k2 = f(y + mid / 2 * k1); k3 = f(y + mid / 2 * k2); k4 = f(y + mid * k3)
                ym = y + mid / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                lo, hi = (mid, hi) if ym[0] > 0 else (lo, mid)
            return 4 * (t + lo)
        y = yn; t += h
e1 = abs(rk4_period(90, 100) / T0 - period_ratio(90)); e2 = abs(rk4_period(90, 200) / T0 - period_ratio(90))
show("period error ratio, step h vs h/2 (expect ~16)", e1 / e2, "16.1-16.4 (at finer steps)", "{:.1f}")
# energy drift of the undamped coupled system at the production step
E0 = None; drift = [0.0]
def rec_drift(t, a, b, va, vb):
    global E0
    E = float(np.sum(energies(a, b, va, vb, K05)))
    if E0 is None: E0 = E
    drift[0] = max(drift[0], abs(E / E0 - 1))
rk4_coupled(np.radians(90), K05, 300, record=rec_drift)
show("max relative energy drift over 300 s (90 deg)", float(drift[0]), "< 1e-8", "{:.1e}")

# ---------------------------------------------------------------- S4 threshold
print("\nS4  Self-trapping threshold at kappa = 0.05 w0^2")
for th, p in [(5, "99.94%"), (75, "99.9%"), (80, "30.1%"), (90, "17.5%"), (120, "6.9%")]:
    show(f"M({th} deg)", 100 * max_transfer(np.array([th]), K05)[0], p, "{:.1f}")


def threshold(k, lo, hi, n_iter=4, spT=400):
    """Find theta_c (smallest angle with M < 1/2) by bracketing with a grid of 9 angles, refined n_iter times."""
    for _ in range(n_iter):
        grid = np.linspace(lo, hi, 9)
        M = max_transfer(grid, k, spT)
        j = np.argmax(M < 0.5)        # first trapped angle
        lo, hi = grid[j - 1], grid[j]
    return 0.5 * (lo + hi)


thc = threshold(K05, 74.0, 78.0, n_iter=5)
show("theta_c by RK4 + bisection (deg)", thc, "75.8837", "{:.4f}")
show("cubic estimate sqrt(32 kappa)/w0 (deg)", np.degrees(np.sqrt(32 * K05)), "72.47", "{:.2f}")
show("cubic estimate sqrt(32 dw/w0) (deg)", np.degrees(np.sqrt(32 * dw / w0)), "71.61", "{:.2f}")


def energy_rule(k):
    """Eq. (4.6): w0^2 (1 - cos t) + k w0^2 t^2/2 = 16 k w0^2."""
    return np.degrees(brentq(lambda t: (1 - np.cos(t)) + 0.5 * k * t**2 - 16 * k, 1e-3, 3.1))


def manevitch_romeo(k):
    """Eq. (B2): k t^2 / 4 = 1 + J0(t) - 2 J0(t/sqrt 2)."""
    F = lambda t: 1 + j0(t) - 2 * j0(t / np.sqrt(2)) - k * t**2 / 4
    # the root we want is the first sign change above the trivial t = 0
    ts = np.linspace(0.05, 3.0, 600); v = F(ts); i = np.argmax(np.sign(v[1:]) != np.sign(v[:-1]))
    return np.degrees(brentq(F, ts[i], ts[i + 1]))


def energy_action(k):
    """Eq. (B1), by quadrature (same method as preprint-v4/code/calc.py)."""
    kp = k * w0**2
    V = lambda t: w0**2 * (1 - np.cos(t)) + 0.5 * kp * t**2
    def act(A):
        E = V(A)
        return 2 * quad(lambda u: np.sqrt(max(2 * (E - V(A * np.sin(u))), 0)) * A * np.cos(u), 0, np.pi / 2, limit=200)[0] / np.pi
    def th2(A):
        E = V(A); w = lambda u: A * np.cos(u) / np.sqrt(max(2 * (E - V(A * np.sin(u))), 1e-300))
        return quad(lambda u: (A * np.sin(u)) ** 2 * w(u), 0, np.pi / 2, limit=200)[0] / quad(w, 0, np.pi / 2, limit=200)[0]
    AofI = lambda I: brentq(lambda A: act(A) - I, 1e-6, 3.1)
    F = lambda t: V(t) - (2 * V(AofI(act(t) / 2)) - kp * th2(AofI(act(t) / 2)))
    return np.degrees(brentq(F, 0.05, 3.0))


SIM = {0.005: 23.01491, 0.0075: 28.24746, 0.01: 32.68751, 0.015: 40.20888, 0.02: 46.63602,
       0.025: 52.37752, 0.035: 62.55592, 0.05: 75.88373, 0.07: 91.73636, 0.1: 113.81106}
print("  Table 1 (simulated theta_c from the paper's threshold run; predictions recomputed here):")
print("   k/w0^2   sim     cubic(%)        energy-action(%)  Manevitch-Romeo(%)  energy rule(%)")
for k, s in SIM.items():
    c = np.degrees(np.sqrt(32 * (np.sqrt(1 + 2 * k) - 1)))
    ea, mr, er = energy_action(k), manevitch_romeo(k), energy_rule(k)
    pc = lambda x: 100 * (x / s - 1)
    print(f"   {k:<7} {s:7.2f}  {c:6.2f}({pc(c):+5.1f})  {ea:7.2f}({pc(ea):+6.2f})  {mr:7.2f}({pc(mr):+6.2f})  {er:7.2f}({pc(er):+7.3f})")
show("re-run: RK4 theta_c at kappa = 0.02 (deg)", threshold(0.02, 45.0, 48.0, n_iter=5), "46.64", "{:.2f}")

# Lame / Floquet check of the pitchfork: in-phase swing of amplitude a becomes unstable at sin^2(a/2) = 2 kappa/w0^2
def floquet(a, k):
    """Floquet exponent (1/s) of y'' + (w0^2 cos th_ip + 2 kappa) y = 0 along the in-phase swing of amplitude a."""
    kp = k * w0**2; T = 4 * ellipk(np.sin(a / 2) ** 2) / w0
    rhs = lambda t, s: [s[1], -w0**2 * np.sin(s[0]), s[3], -(w0**2 * np.cos(s[0]) + 2 * kp) * s[2], s[5], -(w0**2 * np.cos(s[0]) + 2 * kp) * s[4]]
    sol = solve_ivp(rhs, [0, T], [a, 0, 1, 0, 0, 1], method="DOP853", rtol=1e-12, atol=1e-13)
    Mo = np.array([[sol.y[2, -1], sol.y[4, -1]], [sol.y[3, -1], sol.y[5, -1]]])
    tr = np.trace(Mo)
    return (np.arccosh(abs(tr) / 2) / T if abs(tr) > 2 else 0.0), tr


a_pred = 2 * np.arcsin(np.sqrt(2 * K05))
a_num = brentq(lambda a: abs(floquet(a, K05)[1]) - 2, a_pred * 0.9, a_pred * 1.1)
show("pitchfork amplitude: Lame formula (deg)", np.degrees(a_pred), None, "{:.4f}")
show("pitchfork amplitude: Floquet |trace| = 2 (deg)", np.degrees(a_num), "(should match)", "{:.4f}")
show("energy of pitchfork state / kappa", 2 * w0**2 * (1 - np.cos(a_pred)) / kap, "8", "{:.4f}")
# the rule reaches theta = 180 deg when 2 + k pi^2/2 = 16 k
show("energy rule: trapping from rest up to kappa/w0^2 =", 2 / (16 - np.pi**2 / 2), "0.181", "{:.3f}")
show("Manevitch-Romeo at kappa = 0.005 (deg, 3 decimals)", manevitch_romeo(0.005), "22.995 (-0.08%)", "{:.3f}")

# ---------------------------------------------------------------- S5 critical slowing
print("\nS5  Critical slowing (fits to the paper's data/slowing_two_sided.csv)")
D = {"below": [(0.002, 72.630), (0.00311755, 70.428), (0.00485956, 67.324), (0.00757497, 65.117), (0.0118077, 62.013), (0.0184055, 58.908), (0.0286901, 56.701), (0.0447214, 53.597), (0.0697106, 51.395), (0.108663, 48.291), (0.169381, 46.084), (0.264028, 42.980), (0.41156, 40.778), (0.641529, 38.567), (1, 35.467)],
     "above": [(0.002, 36.716), (0.00311755, 34.790), (0.00485956, 33.662), (0.00757497, 32.533), (0.0118077, 30.613), (0.0184055, 29.474), (0.0286901, 28.346), (0.0447214, 27.217), (0.0697106, 25.291), (0.108663, 24.158), (0.169381, 23.025), (0.264028, 21.881), (0.41156, 19.965), (0.641529, 18.827), (1, 17.673)]}
slope = {}
for side, pts in D.items():
    d, t = np.array(pts).T
    B, A = np.polyfit(np.log(d), t, 1); slope[side] = -B
    show(f"{side}: t = A - b ln|d|  ->  A, b", A, None, "{:.2f}"); show("      b (s)", -B, "6.009" if side == "below" else "3.030", "{:.3f}")
show("slope ratio below/above", slope["below"] / slope["above"], "1.98", "{:.3f}")
lam = 1 / slope["below"]
show("measured rate lambda / (kappa/w0)", lam / (kap / w0), "1.063", "{:.3f}")
a_ip = 2 * np.arcsin(np.sqrt(4 * K05))      # in-phase swing carrying the threshold energy 16 kappa in total
lf, _ = floquet(a_ip, K05)
show("Floquet exponent at threshold energy (1/s)", lf, "0.1653", "{:.4f}")
show("  as lambda/(kappa/w0)", lf / (kap / w0), "1.056", "{:.3f}")
om = np.pi * w0 / (2 * ellipk(4 * K05))
show("leading order kappa/omega: slope 1/lambda (s)", om / kap, "6.04", "{:.2f}")

# ---------------------------------------------------------------- S6 damping and the area rule
print("\nS6  Release under weak damping")
Nc = action_deg(75.88373)
gam = 1e-3; state = {"tr": None}
def rec_rel(t, a, b, va, vb):
    if state["tr"] is None:
        E1, E2, Es = energies(a, b, va, vb, K05)
        if E2 / (E1 + E2 + Es) > 0.5:
            state["tr"] = t; state["Nr"] = float(np.squeeze((action(E1) + action(E2)) / Nc))
rk4_coupled(np.radians(90), K05, 700, gam=gam, record=rec_rel)
show("90 deg, gamma = 1e-3: release time (s)", state["tr"], "650", "{:.0f}")
show("  N_r / N_c", state["Nr"], "0.73", "{:.3f}")
show("  equivalent single-pendulum angle (deg)", brentq(lambda d: action_deg(d) - state["Nr"] * Nc, 1, 179), "63.8", "{:.1f}")
show("Q = w0/gamma range (gamma 2e-4 ... 2e-2)", w0 / 2e-4, "15 660 (and 157 at 2e-2)", "{:.0f}")


def lobe_area(Lam):
    """Eq. (6.4): A_s = 2(alpha - sin alpha), cos alpha = 2/Lam - 1."""
    al = np.arccos(2 / Lam - 1); return 2 * (al - np.sin(al))


def lobe_area_numeric(Lam):
    """Direct area of {h < -1, z > 0} in the (phi, z) plane, for checking eq. (6.4)."""
    def width(z):
        c = (1 - Lam * z**2 / 2) / np.sqrt(1 - z**2)
        return 2 * np.arccos(np.clip(c, -1, 1))
    return quad(width, 0, 1, limit=400)[0]


def start_area(L0):
    """Area of the start orbit {h < -L0/2}: A0 = pi - 2 E(m = (2/L0)^2)."""
    return np.pi - 2 * ellipe((2 / L0) ** 2)


def start_area_numeric(L0):
    def width(z):
        c = (L0 / 2 - L0 * z**2 / 2) / np.sqrt(1 - z**2)
        return 2 * np.arccos(np.clip(c, -1, 1))
    return quad(width, 0, 1, limit=400)[0]


show("lobe area A_s(2), formula", lobe_area(2), "pi - 2 = 1.1416", "{:.4f}")
show("lobe area A_s(3): formula - direct integral", lobe_area(3) - lobe_area_numeric(3), "(~0)", "{:.1e}")
show("start area A0(3): formula - direct integral", start_area(3) - start_area_numeric(3), "(~0)", "{:.1e}")


def criterion(L0):
    a = brentq(lambda a: 2 * (a - np.sin(a)) - start_area(L0), 1e-12, np.pi)
    return (2 / (1 + np.cos(a))) / 2         # N_r/N_c = Lambda_r / 2


print("  Table 2: area-criterion column (from Lambda_0 = 2 N0/Nc):")
for k, th0, p in [(0.05, 80, 0.852), (0.05, 85, 0.768), (0.05, 90, 0.716), (0.05, 100, 0.653), (0.05, 110, 0.618), (0.05, 120, 0.595),
                  (0.02, 51.3, 0.780), (0.02, 58.3, 0.669), (0.02, 70.0, 0.594), (0.02, 83.9, 0.557)]:
    Nck = action_deg(SIM[k]); L0 = 2 * action_deg(th0) / Nck
    print(f"   k={k:<5} th0={th0:6.1f}  Lambda0={L0:5.2f}  criterion={criterion(L0):.3f}   paper: {p}")
show("epsilon = gamma/dw at gamma = 2e-4, kappa = 0.05", 2e-4 / dw, "0.0013", "{:.4f}")

if "--long" in sys.argv:
    print("\n  --long: re-running the 90 deg row of Table 2 at gamma = 2e-4 (slow) ...")
    state = {"tr": None}
    rk4_coupled(np.radians(90), K05, 3400, gam=2e-4, record=rec_rel)
    show("  N_r/N_c (90 deg, gamma = 2e-4)", state["Nr"], "0.735", "{:.3f}")
print("\nDone. Every value above should match the paper to the digits shown.")
