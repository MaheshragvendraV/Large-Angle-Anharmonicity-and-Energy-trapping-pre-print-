"""
fig4_helpers.py -- the damped-run routine shared by fig4_memory_gap.py and fig5_trapped_orbit.py.
See the docstring of fig4_memory_gap.py for the release-angle definitions.
"""
import numpy as np
import pendulum_model as pm


def damped_release(start_deg, k_ratio, gamma, h=pm.H_DEFAULT, t_max=6000.0):
    """Integrate many damped runs at once and record the release for each.
    start_deg, k_ratio, gamma: arrays of equal length N. Returns a dict of arrays."""
    start_deg = np.asarray(start_deg, float)
    kappa = np.asarray(k_ratio, float) * pm.W0**2
    gamma = np.asarray(gamma, float)
    N = len(start_deg)
    y = pm.start_state(start_deg)
    E0 = sum(pm.energies(y, kappa))
    out = {key: np.full(N, np.nan) for key in
           ["t50", "E_50", "W2_50", "W1_50", "A1_50", "t40", "E_40", "t60", "E_60"]}
    # window lengths (in steps) for W1 / W2, one per run
    w1 = np.round(pm.linear_swap_time(np.asarray(k_ratio, float)) / h).astype(int)
    w2 = 2 * w1
    # ring buffer holding |theta1| for the last w2.max() steps (row n % size = step n)
    size = w2.max() + 1
    buf = np.zeros((size, N))
    buf[0] = np.abs(y[0])
    cols = np.arange(N)
    amp_last = np.radians(start_deg)        # |theta1| at the latest turning point
    amp_prev = np.radians(start_deg)        # ... and at the one before
    v1_old = y[2].copy()
    n = 0
    while True:
        y = pm.rk4_step(y, h, kappa, gamma)
        n += 1
        t = n * h
        buf[n % size] = np.abs(y[0])
        # turning point of pendulum 1: its velocity changes sign
        turned = np.sign(y[2]) != np.sign(v1_old)
        amp_prev = np.where(turned, amp_last, amp_prev)
        amp_last = np.where(turned, np.abs(y[0]), amp_last)
        v1_old = y[2].copy()
        E1, E2, Es = pm.energies(y, kappa)
        Et = E1 + E2 + Es
        s2 = E2 / Et
        thE = pm.equivalent_amplitude_deg(Et)
        for c, tk, ek in [(0.5, "t50", "E_50"), (0.4, "t40", "E_40"), (0.6, "t60", "E_60")]:
            new = np.isnan(out[tk]) & (s2 >= c)
            out[tk] = np.where(new, t, out[tk])
            out[ek] = np.where(new, thE, out[ek])
            if c == 0.5 and new.any():
                for i in np.where(new)[0]:
                    # the last w steps of run i are rows (n, n-1, ..., n-w+1) mod size
                    rows1 = (n - np.arange(min(w1[i], n + 1))) % size
                    rows2 = (n - np.arange(min(w2[i], n + 1))) % size
                    out["W1_50"][i] = np.degrees(buf[rows1, i].max())
                    out["W2_50"][i] = np.degrees(buf[rows2, i].max())
                    out["A1_50"][i] = np.degrees(max(amp_last[i], amp_prev[i]))
        finished = ~np.isnan(out["t60"]) | (Et < 1e-3 * E0)    # released, or energy gone
        if finished.all() or t >= t_max:
            break
    return out
