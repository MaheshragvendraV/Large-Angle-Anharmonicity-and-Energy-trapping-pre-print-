"""Appendix C: saddle rate of the averaged Hamiltonian, at the model's own threshold (74.74 deg) and at the simulated one."""
import numpy as np
from scipy.integrate import solve_ivp, quad
g=9.81; w0=np.sqrt(g); k=0.05*w0**2
def osc(a, selfspring=True):
    kk=k if selfspring else 0.0
    V=lambda t: w0**2*(1-np.cos(t))+0.5*kk*t*t
    f=lambda t,y:[y[1],-w0**2*np.sin(y[0])-kk*y[0]]
    # period by event
    ev=lambda t,y:y[1]; ev.direction=1
    s=solve_ivp(f,[0,20],[a,0],events=ev,rtol=1e-12,atol=1e-12,method='DOP853')
    T=s.t_events[0][0]  # first time v crosses 0 upward = half? starting at +a, v goes negative, crosses 0 upward at -a (half period)
    T=2*T
    ts=np.linspace(0,T,2048,endpoint=False)
    s=solve_ivp(f,[0,T],[a,0],t_eval=ts,rtol=1e-12,atol=1e-12,method='DOP853')
    c=np.fft.rfft(s.y[0])/len(ts)*2   # cos coefficients (real)
    an=c.real[:16]
    E=V(a); I=np.trapezoid(s.y[1]**2,ts)/(2*np.pi)  # action = (1/2pi) ∮ p dq = (1/2pi)∫ v^2 dt
    return E,I,an
from scipy.optimize import brentq
for kk_,thc in [(0.05,74.74),(0.05,75.88373)]:
    k=kk_*w0**2
    Nc=osc(np.radians(thc))[1]
    a0=brentq(lambda a: osc(a)[1]-Nc/2, 0.05,1.8)
    for da in [2e-3]:
        res=[osc(a0+j*da) for j in (-2,-1,0,1,2)]
        E=np.array([r[0] for r in res]); I=np.array([r[1] for r in res]); A=np.array([r[2] for r in res])
        def d_dI(y,o):
            p=np.polyfit(I-I[2],y,4); return np.polyval(np.polyder(p,o),0)
        S=0;Hqq=0
        for n in range(1,16):
            an=A[:,n]; S+=an[2]*d_dI(an,2)-d_dI(an,1)**2; Hqq+=0.5*k*n*n*an[2]**2
        Hpp=2*d_dI(E,2)-k*S
        print("kappa",kk_,"start",thc,"lam/(k/w0)",np.sqrt(-Hpp*Hqq)/(k/w0), "Hpp",Hpp)
