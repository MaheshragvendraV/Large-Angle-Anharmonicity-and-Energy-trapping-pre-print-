"""
strong_coupling_limit.py -- above which coupling can a pendulum released from rest NOT become
trapped at all?  (Pass 3, Agent 4; checks the "kappa ~ 0.20 w0^2" sentence of the draft, referee fix 25.)

A start angle cannot exceed 180 deg (the pendulum would start upside down). So when theta_c(kappa)
reaches 180 deg, trapping from rest becomes impossible. We compute this limit three ways:

 (a) cubic estimate, eq. (4):   sqrt(32 k) = pi            ->  k = pi^2/32
 (b) rescaled Manevitch-Romeo Eq. (14) (= first-harmonic Bessel averaging, eps = k/2):
         k A^2/4 = 1 + J0(A) - 2 J0(A/sqrt2)   at A = pi
 (c) the full equations (RK4, as fig2): the largest share reaching pendulum 2 within 8 linear swap
     times, for 300 starts from 150.0 to 179.9 deg (0.1-deg steps), for kappa = 0.140 ... 0.200 w0^2.

k = kappa / w0^2 throughout.
Outputs: data/strong_coupling_limit.csv, data/strong_coupling_limit.txt     Run time: about 1 minute.
"""
import os
import numpy as np
from scipy.special import j0
from scipy.optimize import brentq
import pendulum_model as pm
import threshold_theory as tt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
out = []
say = lambda s="": (print(s), out.append(s))


def max_share_one_k(angles_deg, k):
    """Largest s2 within 8 linear swap times, for several start angles at one coupling k."""
    angles_deg = np.atleast_1d(angles_deg).astype(float)
    t_end = 8 * pm.linear_swap_time(k)
    best, _ = pm.max_share(angles_deg, np.full(len(angles_deg), k * pm.W0**2), t_end)
    return best


if __name__ == "__main__":
    k_cubic = np.pi**2 / 32
    k_mr = 4 * (1 + j0(np.pi) - 2 * j0(np.pi / np.sqrt(2))) / np.pi**2
    say("Coupling at which theta_c reaches 180 deg (no trapping from rest above it):")
    say(f"  (a) cubic estimate sqrt(32k) = 180 deg          : k = {k_cubic:.4f}")
    say(f"  (b) rescaled M&R Eq. (14) (Bessel, eps = k/2)   : k = {k_mr:.4f}")

    # (c) simulation: for each coupling, scan starts from 150 to 179.9 deg in 0.1-deg steps.
    #     Near 180 deg the trapped starts become patchy (the motion is very sensitive there), so we
    #     record the lowest trapped start AND how many of the 300 starts are trapped.
    ang = np.round(np.arange(150.0, 179.95, 0.1), 2)
    rows = []
    k_none = np.nan
    say("  (c) full equations (RK4, 8 linear swap times, cutoff 50 %), starts 150.0 ... 179.9 deg in 0.1-deg steps:")
    say("   k       lowest trapped start   trapped starts   rescaled M&R(14)   cubic sqrt(32k)")
    for k in np.round(np.arange(0.140, 0.2001, 0.005), 3):
        trapped = max_share_one_k(ang, k) < 0.5
        first = ang[trapped][0] if trapped.any() else np.nan
        tm = tt.invert(tt.mr_eq14, k / 2, hi_deg=180.0)
        tcub = np.degrees(np.sqrt(32 * k))
        rows.append([k, first, trapped.sum(), tm, tcub])
        if not trapped.any() and np.isnan(k_none):
            k_none = k
        fmt = lambda x: "   none " if np.isnan(x) else f"{x:8.1f}"
        say(f"   {k:5.3f}   {fmt(first)}              {trapped.sum():3d}/300         {fmt(tm)}          {fmt(tcub)}")
    say("   ('none' = no start up to 179.9 deg is trapped; 150.0 = trapped from 150 deg or below)")
    say()
    say(f"VERDICT: the rescaled M&R criterion reaches 180 deg at k = {k_mr:.3f} (the referee's 0.20 is right for that")
    say(f"formula). The full equations stop trapping earlier: no start from rest is trapped for k >= {k_none:.3f}")
    last = [r for r in rows if not np.isnan(r[1])][-1]
    say(f"(last trapped starts at k = {last[0]:.3f}, from {last[1]:.1f} deg). Quote: no trapping from rest above kappa ~ 0.17 w0^2")
    say("(simulation; 0.20 w0^2 from the rescaled criterion). Weak coupling (k << 1) is only marginal there.")

    np.savetxt(os.path.join(DATA, "strong_coupling_limit.csv"), np.array(rows), delimiter=",", fmt="%.4f",
               comments="", header="kappa_over_w0sq,lowest_trapped_start_sim_deg(nan=none up to 179.9),n_trapped_of_300_starts_150_to_179p9,MR_eq14_eps_k_over_2_deg,cubic_sqrt32k_deg")
    with open(os.path.join(DATA, "strong_coupling_limit.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote data/strong_coupling_limit.txt and .csv")
