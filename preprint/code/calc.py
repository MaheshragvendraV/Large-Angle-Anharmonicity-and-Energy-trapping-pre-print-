import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipk
g=9.81; w0=np.sqrt(g)
sim={0.005:23.01491,0.0075:28.24746,0.01:32.68751,0.015:40.20888,0.02:46.63602,0.025:52.37752,0.035:62.55592,0.05:75.88373,0.07:91.73636,0.1:113.81106}
MR={0.005:22.995,0.0075:28.211,0.01:32.631,0.015:40.103,0.02:46.470,0.025:52.141,0.035:62.145,0.05:75.129,0.07:90.342,0.1:110.900}
def eq5(k):
    kap=k*w0**2
    V=lambda t: w0**2*(1-np.cos(t))+0.5*kap*t**2
    def act(A):  # action at amplitude A
        E=V(A); f=lambda t: np.sqrt(max(2*(E-V(t)),0))
        return 2*quad(f,0,A,limit=200)[0]/np.pi
    def th2(A):
        E=V(A)
        # substitute t=A sin u to remove endpoint singularity
        num=quad(lambda u: (A*np.sin(u))**2*A*np.cos(u)/np.sqrt(max(2*(E-V(A*np.sin(u))),1e-300)),0,np.pi/2,limit=200)[0]
        den=quad(lambda u: A*np.cos(u)/np.sqrt(max(2*(E-V(A*np.sin(u))),1e-300)),0,np.pi/2,limit=200)[0]
        return num/den
    def AofI(I): return brentq(lambda A: act(A)-I,1e-6,3.1)
    def F(th):
        N=act(th); A2=AofI(N/2)
        return V(th)-(2*V(A2)-kap*th2(A2))
    return np.degrees(brentq(F,0.05,3.0))
def erule(k):
    return np.degrees(brentq(lambda t:(1-np.cos(t))+0.5*k*t**2-16*k,1e-3,3.1))
def cubic(k):
    dw=np.sqrt(1+2*k)-1; return np.degrees(np.sqrt(32*dw))
print("k sim cubic(%) eq5(%) MR(%) erule(%)")
for k,s in sim.items():
    c=cubic(k); e5=eq5(k); m=MR[k]; er=erule(k)
    f=lambda x:100*(x/s-1)
    print(f"{k:.4f} {s:.2f} {c:.2f}({f(c):+.2f}) {e5:.2f}({f(e5):+.2f}) {m:.2f}({f(m):+.2f}) {er:.2f}({f(er):+.3f})")
# slowing at k=0.05
k=0.05;kap=k*w0**2;m=4*k;om=np.pi*w0/(2*ellipk(m));print('omega',om,'B=om/kap',om/kap, 'dw',w0*(np.sqrt(1+2*k)-1))
# Floquet: inphase orbit energy per pendulum 8kap -> amplitude a
a=2*np.arcsin(np.sqrt(4*k)); T=4*ellipk(np.sin(a/2)**2)/w0
def rhs(t,y):
    th,thd,p,pd,q,qd=y
    c=w0**2*np.cos(th)+2*kap
    return [thd,-w0**2*np.sin(th),pd,-c*p,qd,-c*q]
sol=solve_ivp(rhs,[0,T],[a,0,1,0,0,1],rtol=1e-12,atol=1e-13,method='DOP853')
M=np.array([[sol.y[2,-1],sol.y[4,-1]],[sol.y[3,-1],sol.y[5,-1]]])
mu=np.linalg.eigvals(M); lam=np.log(np.max(np.abs(mu)))/T
print('Floquet lam',lam,'B',1/lam,'lam/(kap/w0)',lam/(kap/w0),'meas 1/5.986 ->',(1/5.986)/(kap/w0),'theory kap/om',(kap/om)/(kap/w0))
# Euler energy gain, 1000 steps/T0, 10 periods
T0=2*np.pi/w0
for A in [10,30,60,90,120]:
    th,v=np.radians(A),0.0; h=T0/1000; E0=w0**2*(1-np.cos(th))
    for i in range(10000):
        th,v=th+h*v, v-h*w0**2*np.sin(th)
    print('Euler',A,100*((0.5*v*v+w0**2*(1-np.cos(th)))/E0-1))
