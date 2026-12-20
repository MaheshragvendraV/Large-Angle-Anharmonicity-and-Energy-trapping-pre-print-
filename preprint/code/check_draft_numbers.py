"""
check_draft_numbers.py -- recompute, from the data files only, the derived numbers that
03-draft-v1.md quotes (percentages, differences, ranges); pass 5 adds the numbers of 03-draft-v3.md, so the paper <-> code diff in
04-code-check.md (Pass 2) can be re-checked with one command. Run after run_all.py.

Output: data/draft_number_check.txt      Run time: about 10 s.
"""
import os
import numpy as np
import pendulum_model as pm
from adiabatic_theory import predict_release_calibrated

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
load = lambda f: np.genfromtxt(os.path.join(DATA, f), delimiter=",", names=True)
out = []
say = lambda s: (print(s), out.append(s))

# ---- Model section
w2 = np.sqrt(pm.W0**2 * 1.1)
say(f"w0 = {pm.W0:.4f} 1/s, T0 = {pm.T0:.4f} s, w2-w1 = {w2-pm.W0:.4f} 1/s, T_lin = {pm.linear_swap_time(0.05):.3f} s")
say(f"Q for gamma = 0.001: {pm.W0/0.001:.0f}; energy left after 10 s: {100*np.exp(-0.001*10):.2f} %")

# ---- threshold estimates: eq. (4) = cubic sqrt(32k), eq. (10) = sqrt(32(w2-w1)/w0)
t = load("threshold_vs_coupling.csv")
for k, tc, e10, cub in zip(t["kappa_over_w0sq"], t["theta_c_sim_deg"], t["estimate_eq10_deg"], t["cubic_dimer_sqrt32k_deg"]):
    say(f"k={k:6.4f}: theta_c = {tc:8.3f}; eq.(4) sqrt(32k) = {cub:7.2f} ({100*(tc-cub)/tc:4.1f} % low); "
        f"eq.(10) = {e10:7.2f} ({100*(tc-e10)/tc:4.1f} % low)")

# ---- slowing
f = load("slowing_fits.csv")
for r in f:
    if r[1] == 0:
        k = r[0]
        say(f"slowing k={k}: B = {r[3]:.2f} s, w0/kappa = {r[5]:.2f} s, ratio {r[3]/r[5]:.3f}, "
            f"1/(w2-w1) = {pm.linear_swap_time(k)/np.pi:.2f} s, B/T_lin = {r[6]:.3f} = {100*(1-r[6]*np.pi):.1f} % below 1/pi, R2 = {r[4]:.5f}")
say(f"B x ln 10 at k=0.05: {6.03873*np.log(10):.1f} s")

# ---- release vs start: simulation vs calibrated and pure theory
rv = load("release_vs_start.csv")
ap = load("adiabatic_prediction.csv")
tc05 = t["theta_c_sim_deg"][np.isclose(t["kappa_over_w0sq"], 0.05)][0]
d_cal, d_pure = [], []
for s, cal, pure in zip(ap["start_deg"], ap["theta_release_cal_deg"], ap["theta_release_pure_deg"]):
    sim = rv["theta_E_at_s2_50_deg"][rv["start_deg"] == s]
    d_cal.append(sim.mean() - cal)
    d_pure.append(sim.mean() - pure)
    say(f"start {s:5.1f}: sim {sim.mean():6.2f} +- {sim.std():.2f} | calibrated {cal:6.2f} (sim higher by {sim.mean()-cal:4.2f})"
        f" | pure {pure:6.2f} (sim higher by {sim.mean()-pure:4.2f})")
say(f"calibrated theory: sim higher by {min(d_cal):.2f} .. {max(d_cal):.2f} deg; pure cubic: {min(d_pure):.2f} .. {max(d_pure):.2f} deg")

# ---- lower bound: deepest possible start (180 deg) in the calibrated theory
for s in [150.0, 180.0]:
    th, L0, A0, Lr = predict_release_calibrated(s, tc05)
    say(f"calibrated prediction for a {s:.0f} deg start: Lambda0 = {L0:.2f}, release at theta_E = {th:.1f} deg")
say(f"calibrated theory's own limit (Lambda = 1): {pm.equivalent_amplitude_deg(pm.W0**2*(1-np.cos(np.radians(tc05)))/2):.2f} deg")

# ---- pass 3 additions (03-draft-v2.md)
say(f"number of couplings in threshold_vs_coupling.csv (Figure 2): {len(t)}")
tt_ = load("theory_thresholds.csv")
for k in [0.05, 0.10]:
    i = np.argmin(np.abs(tt_["kappa_over_w0sq"] - k))
    tc = t["theta_c_sim_deg"][np.isclose(t["kappa_over_w0sq"], k)][0]
    say(f"k={k}: rescaled M&R (14) {tt_['MR_eq14_eps_k_over_2_deg'][i]:.2f} deg ({100*(tc-tt_['MR_eq14_eps_k_over_2_deg'][i])/tc:.1f} % below sim); "
        f"Kovaleva (4.3) {tt_['Kovaleva_eq4p3_sine_coupling_deg'][i]:.2f} deg ({100*(tc-tt_['Kovaleva_eq4p3_sine_coupling_deg'][i])/tc:.1f} % below)")
with open(os.path.join(DATA, "bessel_slowflow_test.txt")) as fh:
    say("bessel_slowflow_test.txt: " + " | ".join(l.strip() for l in fh if l.strip().startswith(("0.100", "Bessel is"))))
with open(os.path.join(DATA, "strong_coupling_limit.txt")) as fh:
    say("strong_coupling_limit.txt: " + " | ".join(l.strip() for l in fh if l.strip().startswith(("(b)", "formula). The full"))))

# ---- pass 5 additions (03-draft-v3.md: energy label Lambda = E/(8 kappa), closed-form release law)
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq
from adiabatic_theory import predict_release_energy, total_start_energy
say("---- pass 5 (draft v3) ----")
k = 0.05
E0 = total_start_energy(90.0, k)
th, L0, I0, Lr = predict_release_energy(90.0, k)
ar = brentq(lambda x: x - np.sin(x) - I0 / 2, 1e-9, np.pi / 2)
say(f"90 deg start, k=0.05: E0 = {E0:.5f} w0^2 (spring share {100*0.5*k*np.radians(90)**2/E0:.1f} %), Lambda0 = {L0:.4f}, "
    f"I0 = {I0:.5f}, alpha_r = {ar:.5f}, Lambda_r = {Lr:.4f}, E_r = 8k Lambda_r = {8*k*Lr:.4f} w0^2, theta_E = {th:.2f} deg")
say(f"180 deg start: release {predict_release_energy(180.0, k)[0]:.2f} deg; lower bound (E = 8k) {np.degrees(np.arccos(1-8*k)):.2f} deg")
thc_en = {kk: np.degrees(brentq(lambda x: (1 - np.cos(x)) + 0.5 * kk * x**2 - 16 * kk, 1e-6, np.pi)) for kk in t["kappa_over_w0sq"]}
errs = [100 * abs(thc_en[kk] / tc - 1) for kk, tc in zip(t["kappa_over_w0sq"], t["theta_c_sim_deg"])]
say(f"eq. (10): theta_c(0.05) = {thc_en[0.05]:.3f} deg; max |error| over {len(errs)} couplings {max(errs):.3f} %; "
    f"check (1-cos)+k th^2/2 at 75.886: {1-np.cos(np.radians(75.886)):.4f} + {0.5*k*np.radians(75.886)**2:.4f}")
for kk in [0.025, 0.05, 0.10]:
    m = 4 * kk
    say(f"eq. (11) k={kk}: w/w0 = {np.pi/(2*ellipk(m)):.4f}, B = {np.pi/(2*kk*ellipk(m)*pm.W0):.3f} s (w0/kappa = {1/(kk*pm.W0):.3f} s)")
ss = np.loadtxt(os.path.join(DATA, "offset_startscan_runs.csv"), delimiter=",", skiprows=1)   # header has a comma in its note
d = []
for s0 in np.unique(ss[:, 0]):
    v = ss[ss[:, 0] == s0, 2]
    pr = predict_release_energy(s0, k)[0]
    d.append(pr - v.mean())
    say(f"start {s0:5.1f}: Q=48000 sim {v.mean():6.2f} +- {v.std():.2f} | energy-label prediction {pr:6.2f} ({pr-v.mean():+.2f})")
say(f"start scan, prediction - sim: {min(d):+.2f} .. {max(d):+.2f} deg")
ot = load("offset_theory.csv")
say("high Q (1.92e5), prediction - sim: " + ", ".join(f"k={a:.3f}: {b-c:+.2f}" for a, b, c in
    zip(ot["kappa_over_w0sq"], ot["rel_energy_anchored"], ot["rel_sim_Q192000"])))
for kk in [0.01, 0.10]:
    tc = t["theta_c_sim_deg"][np.isclose(t["kappa_over_w0sq"], kk)][0]
    s0 = np.radians(90.0 / tc05 * tc)
    say(f"spring share of the start energy, start 1.186 theta_c, k={kk}: {100*0.5*kk*s0**2/total_start_energy(np.degrees(s0), kk):.1f} %")
with open(os.path.join(DATA, "adiabatic_breakdown_summary.txt")) as fh:
    say("figS3 (energy label): " + " | ".join(l.strip() for l in fh if "R^2 vs p" in l or "p_break" in l))

with open(os.path.join(DATA, "draft_number_check.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
