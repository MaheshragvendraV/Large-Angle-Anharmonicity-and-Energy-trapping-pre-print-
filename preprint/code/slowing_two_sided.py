"""slowing_two_sided.py -- Fig. 5 / Section 5 of preprint v4: critical slowing on both sides of theta_c.

kappa = 0.05 w0^2. Below threshold: time of the first full transfer (maximum of the share s2 averaged over one period T0).
Above threshold: time of closest approach (first maximum of s2), and the value of that maximum.
Distances 0.002-1 deg, 15 log-spaced points per side. RK4, h = T0/400, vectorised.
Writes ../data/slowing_two_sided.csv and ../data/slowing_two_sided_summary.txt
"""
import numpy as np
g = 9.81; w0 = np.sqrt(g); T0 = 2*np.pi/w0; H = T0/400; k = 0.05; kap = k*w0**2
THC = float(open("../data/slowing_scan.csv").read().split("\n0.05,")[1].split(",")[0])
d = np.logspace(np.log10(0.002), 0, 15)
starts = np.concatenate([THC - d, THC + d]); side = np.r_[np.full(15, -1), np.full(15, 1)]
y = np.zeros((4, starts.size)); y[0] = np.radians(starts)
def f(y):
    t1, t2, v1, v2 = y
    return np.array([v1, v2, -w0**2*np.sin(t1)-kap*(t1-t2), -w0**2*np.sin(t2)-kap*(t2-t1)])
win = np.where(side < 0, 1.5*(34+6.1*np.log(1/d.max()*0+1/np.r_[d, d])), 1.5*(18+3.1*np.log(1/np.r_[d, d])))
ts = []; S = []; t = 0.0
while t < win.max():
    k1 = f(y); k2 = f(y+H/2*k1); k3 = f(y+H/2*k2); k4 = f(y+H*k3)
    y = y + H/6*(k1+2*k2+2*k3+k4); t += H
    E1 = 0.5*y[2]**2 + w0**2*(1-np.cos(y[0])); E2 = 0.5*y[3]**2 + w0**2*(1-np.cos(y[1]))
    S.append(E2/(E1+E2+0.5*kap*(y[0]-y[1])**2)); ts.append(t)
ts = np.array(ts); S = np.array(S)
# remove the fast ripple: moving average over one period T0 (400 steps)
ker = np.ones(400)/400
Ssm = np.array([np.convolve(S[:, j], ker, mode="same") for j in range(S.shape[1])]).T
best = np.zeros(starts.size); tbest = np.zeros(starts.size)
for j in range(starts.size):
    m = (ts < win[j]) & (ts > T0)
    i = np.argmax(np.where(m, Ssm[:, j], -1)); tbest[j] = ts[i]
    best[j] = S[m, j].max()          # largest raw share (Fig. 5b)
rows = ["side,delta_deg,start_deg,t_s,max_share"]
for s, dd, st, tt, b in zip(side, np.r_[d, d], starts, tbest, best):
    rows.append(f"{'below' if s < 0 else 'above'},{dd:.6g},{st:.6f},{tt:.3f},{b:.4f}")
open("../data/slowing_two_sided.csv", "w").write("\n".join(rows)+"\n")
out = [f"theta_c = {THC:.6f} deg (kappa = 0.05 w0^2)"]
fits = {}
for s, name in [(-1, "below: time to full transfer"), (1, "above: time of closest approach")]:
    m = side == s; x = np.log(np.r_[d, d][m]); B, A = np.polyfit(x, tbest[m], 1)
    res = np.abs(tbest[m] - (A + B*x)).max(); fits[s] = -B
    out.append(f"{name}: t = {A:.2f} - {-B:.3f} ln|d| s, max residual {res:.2f} s")
dw = w0*(np.sqrt(1+2*k)-1)
out.append(f"slope ratio = {fits[-1]/fits[1]:.3f}; lambda = 1/slope_below = {1/fits[-1]:.4f} s^-1 = {1/fits[-1]/(kap/w0):.3f} kappa/w0 = {1/fits[-1]/dw:.3f} dw")
out.append(f"max share above threshold: {best[side>0][-1]*100:.1f}% at 1 deg, {best[side>0][0]*100:.1f}% at 0.002 deg")
open("../data/slowing_two_sided_summary.txt", "w").write("\n".join(out)+"\n"); print("\n".join(out))
