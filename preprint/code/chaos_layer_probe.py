"""
chaos_layer_probe.py -- a first, quick look at the irregular swap times found at kappa = 0.10 w0^2
very close to theta_c (pass 2, Agent 4). Supplementary figure S2 (renumbered in pass 3; was S3).

Question: is there a thin CHAOTIC layer around the slow separatrix, or is it just the normal
(regular) slowing down near a saddle? Three simple tests, each compared with kappa = 0.05,
where no irregularity was seen:

 A. Sensitivity. Start at theta_c - delta and change the start angle by tiny amounts
    (j x 1e-9 deg, j = -4 ... 4). Regular motion: the swap time T50 changes by about
    B x 1e-9/delta (a few microseconds or less). Chaotic motion: T50 jumps around wildly.
 B. Divergence of nearby orbits (a finite-time Lyapunov exponent, Benettin method):
    follow two orbits that start 1e-9 rad apart, measure how fast they separate, put them back
    to 1e-9 every 2 s, and average the logarithmic growth rate over 2000 s.
    Regular (quasi-periodic) motion: the rate keeps falling towards 0 (roughly like ln t / t).
    Chaotic motion: it levels off at a positive value.
 C. Is "trapped or not" a clean step? Classify 201 start angles in theta_c +- 2e-4 deg by
    "largest share in 8 linear swap times >= 50 %" and count how often the answer flips.
    A regular threshold flips once; a chaotic boundary flips many times.

Outputs: data/chaos_layer_probe.txt, data/chaos_ftle.csv, figures/figS2_chaos_layer.png
Run time: about 5 minutes.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pendulum_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
h = pm.H_DEFAULT
# precise thresholds (10 digits) from the slowing scan (fig3_slowing.py)
scan = np.loadtxt(os.path.join(DATA, "slowing_scan.csv"), delimiter=",", skiprows=1)
TC = {round(k, 4): scan[scan[:, 0] == k, 1][0] for k in np.unique(scan[:, 0])}
out = []
say = lambda s="": (print(s, flush=True), out.append(s))


def first_half_transfer(theta0_deg, k_ratio, t_end):
    """T50 = first time s2 >= 0.5 for many runs at once (NaN if not before t_end)."""
    kappa = np.asarray(k_ratio) * pm.W0**2
    y = pm.start_state(theta0_deg)
    T50 = np.full(y.shape[1], np.nan)
    for n in range(1, int(t_end / h) + 1):
        y = pm.rk4_step(y, h, kappa)
        s2 = pm.share2(y, kappa)
        T50 = np.where(np.isnan(T50) & (s2 >= 0.5), n * h, T50)
        if not np.isnan(T50).any():
            break
    return T50


# ------------------------------------------------------------------ A. sensitivity
say("A. Sensitivity of the half-transfer time T50 to start-angle changes of j x 1e-9 deg (j = -4..4)")
deltas = [3e-6, 3e-5, 1e-3]
jj = np.arange(-4, 5)
th0, kk, tags = [], [], []
for k in [0.05, 0.10]:
    for d in deltas:
        for j in jj:
            th0.append(TC[k] - d + j * 1e-9)
            kk.append(k)
            tags.append((k, d))
th0, kk = np.array(th0), np.array(kk)
T50 = first_half_transfer(th0, kk, 3000.0)
say("   kappa   delta(deg)   T50 values (s)                                        spread (s)")
sens = {}
for k in [0.05, 0.10]:
    for d in deltas:
        sel = np.array([t == (k, d) for t in tags])
        v = T50[sel]
        sens[(k, d)] = v
        spread = np.nanmax(v) - np.nanmin(v) if np.isfinite(v).any() else np.nan
        say(f"   {k:4.2f}   {d:8.0e}    " + " ".join(f"{x:7.1f}" for x in v) + f"   {spread:9.3g}"
            + ("  (some > 3000 s)" if np.isnan(v).any() else ""))

# ------------------------------------------------------------------ B. finite-time Lyapunov exponent
say()
say("B. Finite-time Lyapunov exponent (separation renormalised to 1e-9 every 2 s), units 1/s")
cases = [("k=0.10, theta_c - 3e-6 (irregular zone)", 0.10, TC[0.10] - 3e-6),
         ("k=0.10, theta_c - 1e-3 (regular swap times)", 0.10, TC[0.10] - 1e-3),
         ("k=0.10, 100 deg (normal exchange)", 0.10, 100.0),
         ("k=0.10, 135 deg (deeply trapped)", 0.10, 135.0),
         ("k=0.05, theta_c - 3e-6", 0.05, TC[0.05] - 3e-6)]
n_case = len(cases)
k_arr = np.array([c[1] for c in cases] * 2)
y = pm.start_state(np.array([c[2] for c in cases] * 2))
d0 = 1e-9
y[0, n_case:] += d0                              # shadow orbits: theta1 shifted by 1e-9 rad
scale = np.array([1, 1, 1 / pm.W0, 1 / pm.W0])[:, None]   # velocities in units of w0
T_RENORM, T_END = 2.0, 2000.0
steps_per = int(round(T_RENORM / h))
log_sum = np.zeros(n_case)
times, ftle = [], []
for m in range(1, int(T_END / T_RENORM) + 1):
    for _ in range(steps_per):
        y = pm.rk4_step(y, h, k_arr * pm.W0**2)
    diff = (y[:, n_case:] - y[:, :n_case]) * scale
    dist = np.sqrt((diff**2).sum(axis=0))
    log_sum += np.log(dist / d0)
    y[:, n_case:] = y[:, :n_case] + diff / scale * (d0 / dist)     # put the shadow back to 1e-9
    times.append(m * T_RENORM)
    ftle.append(log_sum / (m * T_RENORM))
times, ftle = np.array(times), np.array(ftle)
np.savetxt(os.path.join(DATA, "chaos_ftle.csv"), np.column_stack([times, ftle]), delimiter=",", fmt="%.6g",
           comments="", header="t_s," + ",".join(c[0].replace(",", ";") for c in cases))
for i, c in enumerate(cases):
    v = [ftle[times == t][0, i] for t in (100.0, 500.0, 1000.0, 2000.0)]
    say(f"   {c[0]:45s}: t=100 s {v[0]:.4f} | 500 s {v[1]:.4f} | 1000 s {v[2]:.4f} | 2000 s {v[3]:.4f}")
say(f"   (for scale: slow exchange rate kappa/w0 = {0.10*pm.W0:.3f} 1/s at k = 0.10)")

# ------------------------------------------------------------------ C. is the threshold a clean step?
say()
say("C. 'Transfers >= 50 % within 8 linear swap times?' for 201 starts in theta_c +- 2e-4 deg")
flips = {}
for k in [0.05, 0.10]:
    offs = np.linspace(-2e-4, 2e-4, 201)
    best, _ = pm.max_share(TC[k] + offs, k * pm.W0**2, 8 * pm.linear_swap_time(k))
    yes = best >= 0.5
    n_flip = int(np.count_nonzero(yes[1:] != yes[:-1]))
    flips[k] = (offs, best)
    say(f"   k = {k:4.2f}: answer flips {n_flip} times; transfers for {yes.sum()} of 201 starts "
        f"({np.count_nonzero(yes[offs > 0])} of them ABOVE the quoted theta_c)")

with open(os.path.join(DATA, "chaos_layer_probe.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for i, c in enumerate(cases):
    ax[0].loglog(times, np.maximum(ftle[:, i], 1e-6), label=c[0])
ax[0].loglog(times, 2 * np.log(times) / times, "k:", lw=0.8, label=r"$\sim \ln t / t$ (regular)")
ax[0].set_xlabel("averaging time t (s)")
ax[0].set_ylabel("finite-time Lyapunov exponent (1/s)")
ax[0].set_title("(B) divergence of nearby orbits", fontsize=9)
ax[0].legend(fontsize=6)
for n_, k in enumerate([0.05, 0.10]):
    offs, best = flips[k]
    ax[1 + n_].plot(offs * 1e4, 100 * best, ".", ms=3)
    ax[1 + n_].axhline(50, color="k", lw=0.8)
    ax[1 + n_].set_xlabel(r"$\theta_0-\theta_c$ ($10^{-4}$ deg)")
    ax[1 + n_].set_ylabel("largest share in 8 linear swap times (%)")
    ax[1 + n_].set_title(fr"(C) $\kappa={k}\,\omega_0^2$: threshold as a step?", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "figS2_chaos_layer.png"), dpi=150)
print("figS2 done")
