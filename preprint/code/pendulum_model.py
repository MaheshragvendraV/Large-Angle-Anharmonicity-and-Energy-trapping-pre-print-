"""
pendulum_model.py  --  the shared physics for every script in this folder.

Model (dossier eq. 7): two identical pendulums joined by a linear spring.

    theta1'' = -w0^2 sin(theta1) - kappa (theta1 - theta2) - gamma theta1'
    theta2'' = -w0^2 sin(theta2) + kappa (theta1 - theta2) - gamma theta2'

    w0^2 = g/L, kappa = coupling (in s^-2), gamma = damping rate (s^-1, 0 = no friction).

Energies per unit m L^2 (dossier eq. 8):
    E1 = 1/2 theta1'^2 + w0^2 (1 - cos theta1)
    E2 = 1/2 theta2'^2 + w0^2 (1 - cos theta2)
    Es = 1/2 kappa (theta1 - theta2)^2           (energy stored in the spring)
    share of pendulum 2:  s2 = E2 / (E1 + E2 + Es)

Everything is written so that MANY runs are done at once: the state is a
NumPy array of shape (4, N) -> N different pendulum pairs integrated together.
Row 0 = theta1, row 1 = theta2, row 2 = theta1', row 3 = theta2'.
"""
import numpy as np

# ---------------- parameters (dossier section 6.1) ----------------
G = 9.81                      # m/s^2
L = 1.0                       # m
W0 = np.sqrt(G / L)           # 3.132 s^-1
T0 = 2 * np.pi / W0           # 2.006 s, small-swing period
H_DEFAULT = T0 / 400          # time step: 400 steps per T0 (checked in verification.py)


def linear_swap_time(kappa_over_w0sq):
    """Linear theory: first complete swap at pi / (w2 - w1), w2 = sqrt(w0^2 + 2 kappa)."""
    w1 = W0
    w2 = np.sqrt(W0**2 + 2 * kappa_over_w0sq * W0**2)
    return np.pi / (w2 - w1)


def estimate_theta_c_deg(kappa_over_w0sq):
    """Dossier eq. (10): theta_c ~ sqrt(32 (w2 - w1) / w0), in degrees."""
    w2 = np.sqrt(W0**2 + 2 * kappa_over_w0sq * W0**2)
    return np.degrees(np.sqrt(32 * (w2 - W0) / W0))


# ---------------- the equations of motion ----------------
def rhs(y, kappa, gamma=0.0):
    """Time derivative of the state y (shape (4, N)). kappa, gamma may be arrays of length N."""
    th1, th2, v1, v2 = y
    spring = kappa * (th1 - th2)
    a1 = -W0**2 * np.sin(th1) - spring - gamma * v1
    a2 = -W0**2 * np.sin(th2) + spring - gamma * v2
    return np.array([v1, v2, a1, a2])


def rk4_step(y, h, kappa, gamma=0.0):
    """One classical fourth-order Runge-Kutta step of size h."""
    k1 = rhs(y, kappa, gamma)
    k2 = rhs(y + 0.5 * h * k1, kappa, gamma)
    k3 = rhs(y + 0.5 * h * k2, kappa, gamma)
    k4 = rhs(y + h * k3, kappa, gamma)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def energies(y, kappa):
    """Return E1, E2, Es (each shape (N,) or matching y[0])."""
    th1, th2, v1, v2 = y
    E1 = 0.5 * v1**2 + W0**2 * (1 - np.cos(th1))
    E2 = 0.5 * v2**2 + W0**2 * (1 - np.cos(th2))
    Es = 0.5 * kappa * (th1 - th2)**2
    return E1, E2, Es


def share2(y, kappa):
    """Energy share of pendulum 2, s2 = E2 / (E1 + E2 + Es)."""
    E1, E2, Es = energies(y, kappa)
    return E2 / (E1 + E2 + Es)


def start_state(theta1_deg, theta2_deg=0.0):
    """Both pendulums at rest; pendulum 1 at theta1_deg, pendulum 2 at theta2_deg.
    theta1_deg may be an array -> one column per start angle."""
    th1 = np.radians(np.atleast_1d(np.asarray(theta1_deg, dtype=float)))
    th2 = np.radians(np.broadcast_to(np.asarray(theta2_deg, dtype=float), th1.shape))
    zeros = np.zeros_like(th1)
    return np.array([th1, th2.copy(), zeros, zeros.copy()])


def equivalent_amplitude_deg(E):
    """Amplitude (deg) a single pendulum would have with energy E: E = w0^2 (1 - cos a)."""
    c = 1 - np.asarray(E) / W0**2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ---------------- simple drivers ----------------
def run_history(theta1_deg, kappa, t_end, h=H_DEFAULT, gamma=0.0, every=1, theta2_deg=0.0):
    """Integrate and keep every `every`-th state. Returns t (M,), Y (M, 4, N)."""
    y = start_state(theta1_deg, theta2_deg)
    n_steps = int(round(t_end / h))
    ts, Ys = [0.0], [y.copy()]
    for n in range(1, n_steps + 1):
        y = rk4_step(y, h, kappa, gamma)
        if n % every == 0:
            ts.append(n * h)
            Ys.append(y.copy())
    return np.array(ts), np.array(Ys)


def max_share(theta1_deg, kappa, t_end, h=H_DEFAULT):
    """Largest s2 reached in [0, t_end], and the time it is reached, for each start angle."""
    y = start_state(theta1_deg)
    best = share2(y, kappa)
    t_best = np.zeros_like(best)
    n_steps = int(round(t_end / h))
    for n in range(1, n_steps + 1):
        y = rk4_step(y, h, kappa)
        s = share2(y, kappa)
        better = s > best
        best = np.where(better, s, best)
        t_best = np.where(better, n * h, t_best)
    return best, t_best


# ---------------- threshold search (dossier section 6.2) ----------------
def find_theta_c(kappa_list, lo_deg, hi_deg, cutoff=0.5, tol_deg=1e-3,
                 n_points=16, window_swaps=8, h=H_DEFAULT, verbose=False):
    """Threshold theta_c for several couplings at once, by repeated grid refinement
    (a 'multi-section' version of bisection).

    theta_c is the start angle at which the largest share reaching pendulum 2
    (within `window_swaps` linear swap times) first drops below `cutoff`.

    kappa_list : couplings in units of w0^2
    lo_deg, hi_deg : arrays, a bracket for each coupling (max share >= cutoff at lo, < cutoff at hi)
    Each pass tries n_points angles inside every bracket, so the bracket shrinks
    by a factor (n_points + 1) per pass.
    """
    kap = np.asarray(kappa_list, dtype=float)
    lo = np.array(lo_deg, dtype=float)
    hi = np.array(hi_deg, dtype=float)
    t_end = window_swaps * linear_swap_time(kap).max()
    frac = np.arange(1, n_points + 1) / (n_points + 1)          # interior points 1/17 ... 16/17
    while np.max(hi - lo) > tol_deg:
        # all trial angles for all couplings, flattened into one big batch
        angles = (lo[:, None] + (hi - lo)[:, None] * frac[None, :]).ravel()
        kappas = np.repeat(kap, n_points) * W0**2
        best, _ = max_share(angles, kappas, t_end, h)
        best = best.reshape(len(kap), n_points)
        angles = angles.reshape(len(kap), n_points)
        for i in range(len(kap)):
            above = best[i] >= cutoff                        # still transferring
            # new lo = last angle that still transfers, new hi = first that does not
            if above.any():
                j = np.where(above)[0].max()
                lo[i] = angles[i, j]
                if j + 1 < n_points:
                    hi[i] = angles[i, j + 1]
            else:
                hi[i] = angles[i, 0]
        if verbose:
            print("   bracket widths (deg):", np.array2string(hi - lo, precision=10))
    return 0.5 * (lo + hi), lo, hi


# ---------------- swap times (dossier Table 3) ----------------
def swap_times(theta1_deg, kappa, t_end, h=H_DEFAULT):
    """For each start angle return three swap times (s):
       T50  : first time s2 >= 0.5
       T90  : first time s2 >= 0.9
       Tmax : time of the first full transfer = time of the largest s2 in [0, 3*T50]
              (this reproduces the dossier's 'first maximum of s2', Table 3)
    NaN if s2 never reaches 0.5 before t_end."""
    y = start_state(theta1_deg)
    N = y.shape[1]
    T50 = np.full(N, np.nan)
    T90 = np.full(N, np.nan)
    best = np.zeros(N)
    Tmax = np.full(N, np.nan)
    n_steps = int(round(t_end / h))
    for n in range(1, n_steps + 1):
        y = rk4_step(y, h, kappa)
        t = n * h
        s = share2(y, kappa)
        T50 = np.where(np.isnan(T50) & (s >= 0.5), t, T50)
        T90 = np.where(np.isnan(T90) & (s >= 0.9), t, T90)
        # track the maximum only while t <= 3*T50 (or while T50 is not yet known)
        active = np.isnan(T50) | (t <= 3 * T50)
        better = active & (s > best)
        best = np.where(better, s, best)
        Tmax = np.where(better, t, Tmax)
        if np.all(~np.isnan(T50) & (t > 3 * T50)):
            break
    Tmax = np.where(np.isnan(T50), np.nan, Tmax)
    return T50, T90, Tmax
