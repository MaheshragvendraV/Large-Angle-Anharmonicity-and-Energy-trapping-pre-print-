"""figs_5_6.py -- Figures 5 and 6 of preprint v4 from slowing_two_sided.py and release_action.py output.
Run those two scripts first. Writes ../latex/fig5_slowing.pdf and ../latex/fig6_damping.pdf (+ .png in ../figures)."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import release_action as R
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.linewidth": 0.8})
w0 = R.w0
# ---------- Figure 5
D = np.genfromtxt("../data/slowing_two_sided.csv", delimiter=",", names=True, dtype=None, encoding=None)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for side, c, mk, lab in [("below", "tab:blue", "o", r"$\theta_0<\theta_c$: time to full transfer"), ("above", "tab:red", "s", r"$\theta_0>\theta_c$: time of closest approach")]:
    m = D["side"] == side; x = D["delta_deg"][m]; t = D["t_s"][m]
    B, A = np.polyfit(np.log(x), t, 1)
    ax[0].semilogx(x, t, mk, mfc="none", mec=c, ms=4, label=lab + f" (slope {-B:.2f} s)")
    xx = np.logspace(np.log10(0.0015), 0.05, 50); ax[0].semilogx(xx, A + B*np.log(xx), "-", c=c, lw=0.9)
ax[0].invert_xaxis(); ax[0].set_xlabel(r"$|\theta_0-\theta_c|$ (deg)"); ax[0].set_ylabel("time (s)")
ax[0].legend(fontsize=6.5, frameon=False, loc="lower right"); ax[0].set_ylim(0, 80)
m = D["side"] == "above"
ax[1].semilogx(D["delta_deg"][m], 100*D["max_share"][m], "s", mfc="none", mec="tab:red", ms=4)
ax[1].axhline(50, ls=":", c="k", lw=0.8); ax[1].set_ylim(38, 51); ax[1].invert_xaxis()
ax[1].set_xlabel(r"$\theta_0-\theta_c$ (deg)"); ax[1].set_ylabel("max. share (%)")
for a, l in zip(ax, "ab"): a.text(-0.17, 1.0, f"({l})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig("../latex/fig5_slowing.pdf"); fig.savefig("../figures/fig5_slowing_v5.png", dpi=150)
# ---------- Figure 6
k = 0.05; kap = k*w0**2; gam = 1e-3; H = R.H; Nc = R.action_deg(R.THETA_C[k])
y = np.array([np.radians(90.0), 0, 0, 0]); ts, S, N = [], [], []; t = 0.0; tr = None
def f(y):
    t1, t2, v1, v2 = y
    return np.array([v1, v2, -w0**2*np.sin(t1)-kap*(t1-t2)-gam*v1, -w0**2*np.sin(t2)-kap*(t2-t1)-gam*v2])
i = 0
while t < 1000:
    k1 = f(y); k2 = f(y+H/2*k1); k3 = f(y+H/2*k2); k4 = f(y+H*k3); y = y + H/6*(k1+2*k2+2*k3+k4); t += H; i += 1
    E1 = 0.5*y[2]**2 + w0**2*(1-np.cos(y[0])); E2 = 0.5*y[3]**2 + w0**2*(1-np.cos(y[1]))
    s2 = E2/(E1+E2+0.5*kap*(y[0]-y[1])**2)
    if tr is None and s2 > 0.5: tr = t; Nr = (R.action(E1)+R.action(E2))/Nc
    if i % 20 == 0: ts.append(t); S.append(s2); N.append((R.action(E1)+R.action(E2))/Nc)
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6)); a = ax[0, 0]
a.plot(ts, 100*np.array(S), c="0.6", lw=0.4); a.set_xlabel("time (s)"); a.set_ylabel("energy in pendulum 2 (%)")
b = a.twinx(); b.plot(ts, N, c="tab:blue", lw=1.2); b.axhline(1, ls="--", c="tab:red", lw=0.8)
b.plot([tr], [Nr], "o", c="tab:red", ms=5); b.set_ylabel(r"total action $N/N_c$", color="tab:blue"); b.set_ylim(0, 1.5)
T = np.genfromtxt("../data/release_action_table2.csv", delimiter=",", names=True)
LL = np.linspace(2.02, 6.3, 120); a = ax[0, 1]
a.plot(LL, [R.criterion(l) for l in LL], "k-", lw=1, label="area criterion, Eqs. (9)-(10)")
for kk, mk, c in [(0.05, "o", "tab:blue"), (0.02, "^", "tab:green")]:
    m = T["kappa"] == kk; eps = 2e-4/(w0*(np.sqrt(1+2*kk)-1))
    a.plot(T["Lambda0"][m], T["Nr_over_Nc_sim"][m], mk, mfc="none", mec=c, ms=5, label=rf"RK4, $\kappa={kk}\omega_0^2$, $\epsilon={eps:.4f}$")
a.axhline(1, ls="--", c="tab:red", lw=0.8); a.set_xlabel(r"initial $\Lambda_0=2N_0/N_c$"); a.set_ylabel(r"action at release $N_r/N_c$")
a.legend(fontsize=6.5, frameon=False); a.set_ylim(0.48, 1.05)
Ens = np.genfromtxt("../data/release_action_ensemble.csv", delimiter=",", names=True)
ad = Ens["eps"] < 0.05
for a, col, lab in [(ax[1, 0], "mean_dev", r"mean of $N_r/N_c$ $-$ criterion"), (ax[1, 1], "std_dev", r"std of $N_r/N_c$")]:
    a.semilogx(Ens["eps"][ad], Ens[col][ad], "o", c="tab:blue", ms=4, label="adiabatic regime")
    a.semilogx(Ens["eps"][~ad], Ens[col][~ad], "o", mfc="none", mec="tab:blue", ms=4, label="non-adiabatic")
    a.set_xlabel(r"adiabaticity $\epsilon=\gamma/\Delta\omega$"); a.set_ylabel(lab)
ax[1, 0].axhline(0, c="k", lw=0.6); ax[1, 0].legend(fontsize=6.5, frameon=False)
ax[1, 1].set_yscale("log"); ee = np.logspace(-3.1, -1.3, 40); ax[1, 1].plot(ee, 0.45*ee*np.log(1/ee), "k-", lw=0.9, label=r"$0.45\,\epsilon\ln(1/\epsilon)$")
ax[1, 1].legend(fontsize=6.5, frameon=False)
for a, l in zip(ax.flat, "abcd"): a.text(-0.2, 1.02, f"({l})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig("../latex/fig6_damping.pdf"); fig.savefig("../figures/fig6_damping_v5.png", dpi=150)
print(f"fig6a: release at {tr:.1f} s, Nr/Nc = {Nr:.3f}")
