"""make_figures.py -- draws all six figures of the paper (run from this folder, about one minute).
Figures 1 and 2 are computed here. Figures 3-6 read ../data (threshold_vs_coupling.csv, max_transfer_vs_angle.csv,
slowing_two_sided.csv, release_action_*.csv); the two time series (Figs. 3a, 6a) are integrated here with RK4."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging; logging.getLogger("fontTools").setLevel(logging.ERROR)
from scipy.special import ellipk, j0
from scipy.optimize import brentq
import release_action as R
ns = {}
exec(open("calc.py").read().split('print("k sim')[0], ns)        # prediction formulas only
cubic, eaction, erule = ns["cubic"], ns["eq5"], ns["erule"]
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "legend.frameon": False, "axes.linewidth": 0.7, "lines.linewidth": 1.3, "xtick.direction": "in", "ytick.direction": "in",
    "axes.unicode_minus": False, "pdf.fonttype": 42})
BLUE, RED, GREEN, ORANGE, GREY = "#1f5fa8", "#c0392b", "#2e8b57", "#d98200", "#7f7f7f"
w0 = np.sqrt(9.81); T0 = 2*np.pi/w0; TC = 75.8837
W = 6.3
def tag(axes):
    for a, l in zip(np.ravel(axes), "abcd"): a.set_title(f"({l})", loc="left", fontsize=10, pad=5)
def save(fig, name): fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=200); plt.close(fig)
def series(deg, k, t_end, gam=0.0):
    """RK4, 400 steps per T0. Returns t, s2, total action (one column per start)."""
    kp = k*w0**2; h = T0/400; y = np.zeros((4, len(deg))); y[0] = np.radians(deg)
    def f(y):
        a, b, u, v = y; s = kp*(a - b)
        return np.array([u, v, -w0**2*np.sin(a) - s - gam*u, -w0**2*np.sin(b) + s - gam*v])
    t, S, N = [], [], []
    for i in range(int(t_end/h)):
        k1 = f(y); k2 = f(y + h/2*k1); k3 = f(y + h/2*k2); k4 = f(y + h*k3); y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
        if i % 20 == 0 or gam > 0:
            a, b, u, v = y; E1 = u*u/2 + w0**2*(1 - np.cos(a)); E2 = v*v/2 + w0**2*(1 - np.cos(b))
            t.append((i + 1)*h); S.append(E2/(E1 + E2 + kp/2*(a - b)**2)); N.append((E1, E2))
    return np.array(t), np.array(S), np.array(N)

# ---------------------------------------------------------------- Figure 1
fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained")
a = ax[0]; a.set_aspect("equal"); a.axis("off"); a.set_xlim(-0.45, 1.95); a.set_ylim(-1.3, 0.22)
a.plot([-0.35, 1.75], [0, 0], "k-", lw=3)
P = [(0.15, np.radians(35)), (1.15, np.radians(13))]; d = 0.5; at = []
for i, (x, th) in enumerate(P):
    e = np.array([np.sin(th), -np.cos(th)]); p0 = np.array([x, 0]); p1 = p0 + e
    a.plot([x, x], [0, -1.12], ":", c=GREY, lw=0.9); a.plot(*zip(p0, p1), "k-", lw=1.4); a.plot(*p1, "o", c=BLUE, ms=12)
    at.append(p0 + d*e); g = np.linspace(0, th, 30); r = 0.8
    a.plot(x + r*np.sin(g), -r*np.cos(g), "k-", lw=0.7)
    a.text(x + (0.93*np.sin(th/2) if i == 0 else -0.1), (-0.94*np.cos(th/2) if i == 0 else -0.82), rf"$\theta_{i+1}$", ha="center", va="center")
s = np.linspace(0, 1, 400); u = at[1] - at[0]; n = np.array([-u[1], u[0]])/np.hypot(*u)
env = 0.035*np.sin(2*np.pi*9*np.clip((s - 0.12)/0.76, 0, 1)); xy = at[0] + np.outer(s, u) + np.outer(env, n)
a.plot(*xy.T, c=RED, lw=1.1); a.text(*(at[0] + 0.5*u + [0, 0.1]), "$k$", c=RED, ha="center")
off = np.array([-np.cos(P[0][1]), -np.sin(P[0][1])])*0.13
a.text(*(np.array([P[0][0], 0]) + 0.27*np.array([np.sin(P[0][1]), -np.cos(P[0][1])]) - off*0.9), "$d$", ha="center", va="center")
a.annotate("", (-0.2, -1), (-0.2, 0), arrowprops=dict(arrowstyle="<->", lw=0.7)); a.text(-0.32, -0.5, "$L$", ha="center", va="center")
b = ax[1]; Lam = 2.7; ph, z = np.meshgrid(np.linspace(-np.pi, np.pi, 500), np.linspace(-0.9999, 0.9999, 500))
h = -Lam/2*z**2 - np.sqrt(1 - z**2)*np.cos(ph)
b.contour(ph, z, h, levels=[-1.48, -1.2, -1.1, -0.8, -0.5, -0.2, 0.1, 0.4, 0.7, 0.9], colors="0.75", linewidths=0.6, linestyles="-")
b.contour(ph, z, h, levels=[-1], colors=RED, linewidths=1.6, linestyles="-")
b.contour(ph, np.where(z > 0, z, np.nan), h, levels=[-Lam/2], colors=BLUE, linewidths=1.6, linestyles="--")
zs = np.sqrt(1 - 1/Lam**2); b.plot([0, 0], [zs, -zs], "kx", ms=5); b.plot(0, 0, "o", c=RED, ms=5)
bb = dict(fc="white", ec="none", pad=1)
b.annotate("start at $z=1$ (trapped)", (0.42, 0.72), (0.95, 0.42), c=BLUE, fontsize=7.5, bbox=bb, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
b.text(0.3, 0, "saddle", c=RED, fontsize=8, va="center", bbox=bb); b.text(-1.5, -0.42, "separatrix", c=RED, fontsize=8, ha="right", bbox=bb)
b.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"]); b.set_yticks([-1, -0.5, 0, 0.5, 1]); b.set_ylim(-1, 1)
b.set_xlabel(r"phase difference $\varphi$"); b.set_ylabel(r"imbalance $z$"); tag(ax); save(fig, "fig1_model")

# ---------------------------------------------------------------- Figure 2
def ratio(deg): return 2/np.pi*ellipk(np.sin(np.radians(deg)/2)**2)
def rk4_single(deg, n):
    """One quarter period and one full cycle at n steps per exact period: relative period error, a3/a1, a5/a1."""
    f = lambda x: -w0**2*np.sin(x)
    def st(x, v, h):
        k1, l1 = v, f(x); k2, l2 = v + h/2*l1, f(x + h/2*k1); k3, l3 = v + h/2*l2, f(x + h/2*k2); k4, l4 = v + h*l3, f(x + h*k3)
        return x + h/6*(k1 + 2*k2 + 2*k3 + k4), v + h/6*(l1 + 2*l2 + 2*l3 + l4)
    T = T0*ratio(deg); h = T/n; x, v = np.radians(deg), 0.0; X = []; quarter = None
    for i in range(n):
        X.append(x); xo, vo = x, v; x, v = st(x, v, h)
        if quarter is None and x <= 0: quarter = i*h + brentq(lambda q: st(xo, vo, q)[0], 0, h*1.0000001, xtol=1e-15)
    F = np.abs(np.fft.rfft(X)); return abs(4*quarter/T - 1), F[3]/F[1], F[5]/F[1]
def exact_h(deg, m):
    k2 = np.sin(np.radians(deg)/2)**2; q = np.pi*ellipk(1 - k2)/ellipk(k2)/2; return np.cosh(q)/(m*np.cosh(m*q))
A = np.linspace(1, 179.5, 500); P = np.array([5, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 160, 170, 175, 179])
r = np.radians(A); E = np.array([rk4_single(d, 2000) for d in P])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained"); a = ax[0]
a.plot(A, ratio(A), "k-", label="exact (AGM)"); a.plot(A, 1 + r**2/16 + 11*r**4/3072, "--", c=GREEN, label="two-term series")
m = A > 100; a.plot(A[m], 2/np.pi*np.log(8/(np.pi - r[m])), ":", c=ORANGE, lw=2, label="logarithmic law")
a.plot(P, ratio(P)*1, "o", mfc="none", mec=RED, ms=4, label="RK4"); a.set_ylim(0.95, 4.2); a.set_xlim(0, 182)
a.set_xlabel(r"amplitude $\theta_0$ (deg)"); a.set_ylabel(r"$T/T_0$"); a.legend(loc="upper left")
b = ax[1]; b.semilogy(A, exact_h(A, 3), "k-", lw=1); b.semilogy(A, exact_h(A, 5), "k--", lw=1)
b.semilogy(P, E[:, 1], "o", mfc="none", mec=RED, ms=4); b.semilogy(P, E[:, 2], "^", mfc="none", mec=GREEN, ms=4)
b.semilogy(P, E[:, 0], "s", c=BLUE, ms=3.5); b.set_ylim(1e-14, 3); b.set_xlim(0, 182)
b.text(62, 0.09, "$a_3/a_1$", c=RED); b.text(75, 2e-6, "$a_5/a_1$", c=GREEN); b.text(35, 1e-11, "RK4 period error", c=BLUE)
b.set_xlabel(r"amplitude $\theta_0$ (deg)"); b.set_ylabel("relative size"); tag(ax); save(fig, "fig2_single")

# ---------------------------------------------------------------- Figure 3
t, S, _ = series([5, 75, 80, 90], 0.05, 100)
Mx = np.genfromtxt("../data/max_transfer_vs_angle.csv", delimiter=",", names=True)
fig, ax = plt.subplots(1, 2, figsize=(W, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]}); a = ax[0]
for j, (d, c, ls) in enumerate([(5, GREY, "-"), (75, BLUE, "-"), (80, RED, "-"), (90, "k", "-")]): a.plot(t, 100*S[:, j], ls, c=c, lw=1, label=rf"${d}^\circ$")
a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20)); a.set_xlim(0, 100); a.legend(ncol=4, loc="upper center", columnspacing=1.2, handlelength=1.3)
a.set_xlabel("time (s)"); a.set_ylabel("energy in pendulum 2 (%)")
b = ax[1]; b.plot(Mx["start_deg"], 100*Mx["max_s2"], ".-", c=BLUE, ms=3, lw=0.8); b.axvline(TC, ls="--", c=RED, lw=1)
b.text(TC + 4, 80, r"$\theta_c=75.88^\circ$", c=RED); b.axhline(50, ls=":", c=GREY, lw=0.8); b.set_xlim(0, 150); b.set_ylim(0, 105)
b.set_xlabel(r"release angle $\theta_0$ (deg)"); b.set_ylabel("maximum share (%)"); tag(ax); save(fig, "fig3_exchange")

# ---------------------------------------------------------------- Figure 4
sim = ns["sim"]; ks = np.array(sorted(sim)); s = np.array([sim[k] for k in ks]); kk = np.linspace(0.003, 0.105, 50)
mr = lambda k: np.degrees(brentq(lambda A: k*A*A/4 - (1 + j0(A) - 2*j0(A/np.sqrt(2))), 0.05, 3.1))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
for fn, c, ls, mk, lab in [(cubic, GREY, "--", "s", "cubic, Eq. (4)"), (eaction, BLUE, "-", "o", "energy-action, Eq. (9)"),
                           (mr, GREEN, "-.", "^", "Manevitch-Romeo, Eq. (10)"), (erule, "k", ":", "D", "energy rule, Eq. (5)")]:
    ax[0].plot(kk, [fn(k) for k in kk], ls, c=c, label=lab, lw=1.8 if ls == ":" else 1.1)
    ax[1].loglog(ks, 100*np.abs(np.array([fn(k) for k in ks])/s - 1), ls, marker=mk, c=c, ms=3.5, lw=1)
ax[0].plot(ks, s, "o", mfc="none", mec=RED, ms=5, label="simulation"); ax[0].set_ylim(10, 122); ax[0].legend(loc="lower right", fontsize=7.5)
ax[1].text(0.03, 2e-4, "colours as in (a)", fontsize=8)
for a in ax: a.set_xlabel(r"coupling $\kappa/\omega_0^2$")
ax[0].set_ylabel(r"threshold $\theta_c$ (deg)"); ax[1].set_ylabel("size of the error (%)"); tag(ax); save(fig, "fig4_threshold")

# ---------------------------------------------------------------- Figure 5
D = np.genfromtxt("../data/slowing_two_sided.csv", delimiter=",", names=True, dtype=None, encoding=None)
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
for side, c, mk, lab in [("below", BLUE, "o", r"below $\theta_c$"), ("above", RED, "s", r"above $\theta_c$")]:
    m = D["side"] == side; x = D["delta_deg"][m]; tt = D["t_s"][m]; B, A0 = np.polyfit(np.log(x), tt, 1)
    ax[0].semilogx(x, tt, mk, mfc="none", mec=c, ms=4, label=lab + f": slope {-B:.2f} s"); xx = np.logspace(-2.8, 0.08, 50); ax[0].semilogx(xx, A0 + B*np.log(xx), "-", c=c, lw=1)
ax[0].invert_xaxis(); ax[0].set_ylim(0, 100); ax[0].legend(loc="upper left"); ax[0].set_xlabel(r"$|\theta_0-\theta_c|$ (deg)"); ax[0].set_ylabel("exchange time (s)")
m = D["side"] == "above"; ax[1].semilogx(D["delta_deg"][m], 100*D["max_share"][m], "s", mfc="none", mec=RED, ms=4)
ax[1].axhline(50, ls=":", c="k", lw=1); ax[1].text(1, 50.3, "equal sharing", fontsize=8); ax[1].set_ylim(38, 52); ax[1].invert_xaxis()
ax[1].set_xlabel(r"$\theta_0-\theta_c$ (deg)"); ax[1].set_ylabel("maximum share (%)"); tag(ax); save(fig, "fig5_slowing")

# ---------------------------------------------------------------- Figure 6
t, S, EE = series([90], 0.05, 1000, 1e-3); S = S[:, 0]; Nc = R.action_deg(R.THETA_C[0.05])
j = int(np.argmax(S > 0.5)); NN = (R.action(EE[::20, 0, 0]) + R.action(EE[::20, 1, 0]))/Nc; Nr = (R.action(EE[j, 0, 0]) + R.action(EE[j, 1, 0]))/Nc
print(f"Fig. 6a: release at {t[j]:.1f} s, N_r/N_c = {Nr:.3f}")
fig, ax = plt.subplots(2, 2, figsize=(W, 4.7), layout="constrained"); a = ax[0, 0]
a.plot(t[::20], 100*S[::20], c="0.65", lw=0.5); a.set_xlim(0, 1000); a.set_ylim(0, 105); a.set_xlabel("time (s)"); a.set_ylabel("energy in pendulum 2 (%)")
b = a.twinx(); b.plot(t[::20], NN, c=BLUE); b.axhline(1, ls="--", c=RED, lw=1); b.plot(t[j], Nr, "o", c=RED, ms=5)
b.set_ylim(0, 1.5); b.set_ylabel(r"action $N/N_c$", color=BLUE); b.tick_params(axis="y", colors=BLUE)
T = np.genfromtxt("../data/release_action_table2.csv", delimiter=",", names=True); LL = np.linspace(2.0001, 6.3, 200); a = ax[0, 1]
a.plot(LL, [R.criterion(l) for l in LL], "k-", label="area criterion")
for k, mk, c in [(0.05, "o", BLUE), (0.02, "^", GREEN)]:
    m = T["kappa"] == k; a.plot(T["Lambda0"][m], T["Nr_over_Nc_sim"][m], mk, mfc="none", mec=c, ms=5, label=rf"RK4, $\kappa={k}\,\omega_0^2$")
a.axhline(1, ls="--", c=RED, lw=1); a.set_ylim(0.45, 1.05); a.set_xlabel(r"starting $\Lambda_0$"); a.set_ylabel(r"release action $N_r/N_c$"); a.legend(loc="upper right", bbox_to_anchor=(1, 0.92))
G = np.genfromtxt("../data/release_action_ensemble.csv", delimiter=",", names=True); ad = G["eps"] < 0.05
for a, col, lab in [(ax[1, 0], "mean_dev", "mean deviation"), (ax[1, 1], "std_dev", "standard deviation")]:
    a.semilogx(G["eps"][ad], G[col][ad], "o", c=BLUE, ms=4.5, label="slow damping"); a.semilogx(G["eps"][~ad], G[col][~ad], "o", mfc="none", mec=BLUE, ms=4.5, label="fast damping")
    a.set_xlabel(r"$\epsilon=\gamma/\Delta\omega$"); a.set_ylabel(lab); a.set_xlim(8e-4, 0.2)
ax[1, 0].axhline(0, c="k", lw=0.6); ax[1, 0].legend(loc="lower left"); ax[1, 1].set_yscale("log"); ax[1, 1].set_ylim(2e-3, 0.3)
ee = np.logspace(-3.05, -1.4, 60); ax[1, 1].plot(ee, 0.47*ee*np.log(1/ee), "k-", lw=1, label=r"$0.47\,\epsilon\,\ln(1/\epsilon)$"); ax[1, 1].legend(loc="upper left")
tag(ax); save(fig, "fig6_damping")
