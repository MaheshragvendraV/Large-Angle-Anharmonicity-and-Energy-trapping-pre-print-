"""release_action.py -- Section 6 of preprint v4: release action under weak damping.

(1) Table 2: release action N_r/N_c at gamma = 2e-4 s^-1 (Q = 15660) for kappa = 0.05 and 0.02 w0^2,
    compared with the closed-form separatrix-area criterion (Eqs. 9-10).
(2) Fig. 6(c,d): 16 starts in 89-91 deg at kappa = 0.05 w0^2 for seven damping rates; mean and
    standard deviation of N_r/N_c - criterion, against eps = gamma/dw.
Release = first time the energy share of pendulum 2 exceeds 1/2. N_r = I(E1) + I(E2), exact pendulum
action (Eq. 8). N_c = I(theta_c sim). Lambda0 = 2 N0/N_c. RK4, h = T0/400, all runs vectorised.
Writes ../data/release_action_table2.csv, ../data/release_action_ensemble.csv, ../data/release_action_summary.txt
"""
import numpy as np
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq

g = 9.81; w0 = np.sqrt(g); T0 = 2*np.pi/w0; H = T0/400
THETA_C = {0.05: 75.88373, 0.02: 46.63602}   # simulated thresholds, data/threshold_vs_coupling.csv

def action(E):
    m = np.clip(E/(2*w0**2), 0, 1-1e-15)
    return 8*w0/np.pi*(ellipe(m) - (1-m)*ellipk(m))

def action_deg(th):
    return action(w0**2*(1-np.cos(np.radians(th))))

def criterion(L0):
    A0 = np.pi - 2*ellipe((2/L0)**2)             # area of the start orbit
    a = brentq(lambda a: 2*(a-np.sin(a)) - A0, 1e-12, np.pi)
    return (2/(1+np.cos(a)))/2                   # N_r/N_c = Lambda_r/2

def run(theta0_deg, k, gamma, t_max):
    kap = k*w0**2
    th0 = np.radians(np.atleast_1d(theta0_deg)).astype(float); n = th0.size
    y = np.zeros((4, n)); y[0] = th0
    def f(y):
        t1, t2, v1, v2 = y
        return np.array([v1, v2, -w0**2*np.sin(t1)-kap*(t1-t2)-gamma*v1, -w0**2*np.sin(t2)-kap*(t2-t1)-gamma*v2])
    Nr = np.full(n, np.nan); tr = np.full(n, np.nan); t = 0.0
    while t < t_max and np.isnan(Nr).any():
        k1 = f(y); k2 = f(y+H/2*k1); k3 = f(y+H/2*k2); k4 = f(y+H*k3)
        y = y + H/6*(k1+2*k2+2*k3+k4); t += H
        E1 = 0.5*y[2]**2 + w0**2*(1-np.cos(y[0])); E2 = 0.5*y[3]**2 + w0**2*(1-np.cos(y[1]))
        s2 = E2/(E1+E2+0.5*kap*(y[0]-y[1])**2)
        new = np.isnan(Nr) & (s2 > 0.5)
        Nr[new] = action(E1[new]) + action(E2[new]); tr[new] = t
    return Nr, tr

if __name__ == "__main__":
    out = []
    rows = ["kappa,theta0_deg,Lambda0,Nr_over_Nc_sim,criterion,deviation_percent,theta_eq_deg,t_release_s"]
    for k, starts in [(0.05, [80, 85, 90, 100, 110, 120]), (0.02, [51.3, 58.3, 70.0, 83.9])]:
        Nc = action_deg(THETA_C[k]); Nr, tr = run(starts, k, 2e-4, 20000)
        for th, nr, t in zip(starts, Nr, tr):
            L0 = 2*action_deg(th)/Nc; c = criterion(L0); x = nr/Nc
            teq = brentq(lambda a: action_deg(a) - nr, 1e-3, 179.9)
            rows.append(f"{k},{th},{L0:.3f},{x:.4f},{c:.4f},{100*(x/c-1):+.2f},{teq:.2f},{t:.1f}")
            out.append(f"k={k} th0={th:6.1f} L0={L0:.2f} Nr/Nc={x:.3f} crit={c:.3f} dev={100*(x/c-1):+.1f}% theta_eq={teq:.1f} t_r={t:.0f}s")
    open("../data/release_action_table2.csv", "w").write("\n".join(rows)+"\n")
    dw = w0*(np.sqrt(1.1)-1); Nc = action_deg(THETA_C[0.05]); starts = np.linspace(89, 91, 16)
    L0 = 2*action_deg(starts)/Nc; crit = np.array([criterion(l) for l in L0])
    erows = ["gamma,eps,mean_dev,std_dev,std_over_eps_ln"]
    out.append("\nensemble kappa=0.05, 16 starts 89-91 deg: gamma eps mean(Nr/Nc-crit) std  std/(eps ln(1/eps))")
    for gam in [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]:
        Nr, tr = run(starts, 0.05, gam, 30/gam)
        d = Nr/Nc - crit; eps = gam/dw
        erows.append(f"{gam},{eps:.5f},{np.nanmean(d):+.4f},{np.nanstd(d, ddof=1):.5f},{np.nanstd(d, ddof=1)/(eps*np.log(1/eps)):.3f}")
        out.append(f"  {gam:.0e} {eps:.4f} {np.nanmean(d):+.4f} {np.nanstd(d, ddof=1):.5f} {np.nanstd(d, ddof=1)/(eps*np.log(1/eps)):.3f}  (released {np.isfinite(Nr).sum()}/16)")
    open("../data/release_action_ensemble.csv", "w").write("\n".join(erows)+"\n")
    open("../data/release_action_summary.txt", "w").write("\n".join(out)+"\n")
    print("\n".join(out))
