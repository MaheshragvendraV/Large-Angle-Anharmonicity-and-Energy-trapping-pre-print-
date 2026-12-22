"""Table 1: simulated thresholds. theta_c = smallest start with max share < 1/2 within 8 linear swap times.
RK4, 400 steps per T0; each start interval is narrowed to about 1e-4 deg. Uses all CPU cores; takes a few minutes. Then checks strong coupling."""
import numpy as np
w0 = np.sqrt(9.81); T0 = 2*np.pi/w0; h = T0/400
def max_share(deg, k):
    kp = k*w0**2; y = np.zeros((4, len(deg))); y[0] = np.radians(deg); m = np.zeros(len(deg))
    def f(y):
        a, b, u, v = y; s = kp*(a - b); return np.array([u, v, -w0**2*np.sin(a) - s, -w0**2*np.sin(b) + s])
    for _ in range(int(np.ceil(8*np.pi/(w0*(np.sqrt(1 + 2*k) - 1))/h))):
        k1 = f(y); k2 = f(y + h/2*k1); k3 = f(y + h/2*k2); k4 = f(y + h*k3); y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
        a, b, u, v = y; E2 = v*v/2 + w0**2*(1 - np.cos(b)); E = E2 + u*u/2 + w0**2*(1 - np.cos(a)) + kp/2*(a - b)**2
        m = np.maximum(m, E2/E)
    return m
def theta_c(k):
    c = np.degrees(np.sqrt(32*k)); lo, hi = 0.97*c, 1.15*c
    for _ in range(5):
        g = np.linspace(lo, hi, 11); j = np.argmax(max_share(g, k) < 0.5); lo, hi = g[j-1], g[j]
    return f"kappa/w0^2 = {k:<6}  theta_c = {(lo + hi)/2:.4f} deg"
def strong(k):
    return f"kappa/w0^2 = {k}: smallest maximum share for starts 20-179.9 deg = {max_share(np.linspace(20, 179.9, 80), k).min():.3f}"
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool() as p:
        a = p.map_async(theta_c, (0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.1), chunksize=1)
        b = p.map_async(strong, (0.17, 0.172, 0.174, 0.175, 0.18, 0.2), chunksize=1)
        print("\n".join(a.get() + b.get()))
