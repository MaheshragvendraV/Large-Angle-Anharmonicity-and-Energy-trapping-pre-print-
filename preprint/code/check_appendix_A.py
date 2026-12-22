"""Checks for appendix A and equation (10): RK4 period error, order, Euler drift, harmonics, Manevitch-Romeo and Kovaleva numbers."""
import numpy as np
from scipy.special import ellipk,j0
from scipy.optimize import brentq
w0=np.sqrt(9.81);T0=2*np.pi/w0
def step(a,v,h):
    f=lambda a:-w0**2*np.sin(a)
    k1,l1=v,f(a);k2,l2=v+h/2*l1,f(a+h/2*k1);k3,l3=v+h/2*l2,f(a+h/2*k2);k4,l4=v+h*l3,f(a+h*k3)
    return a+h/6*(k1+2*k2+2*k3+k4),v+h/6*(l1+2*l2+2*l3+l4)
def per(d,n):
    T=4/w0*ellipk(np.sin(np.radians(d)/2)**2);h=T/n;a,v=np.radians(d),0.;t=0
    while a>0: a0,v0,t0=a,v,t;a,v=step(a,v,h);t+=h
    x=brentq(lambda x:step(a0,v0,x)[0],0,h,xtol=1e-15,rtol=1e-15)
    return 4*(t0+x)/T-1
for d in (10,30,60,90,120,160,179): print('period relerr 2000/T',d,'%.2e'%per(d,2000))
for d in (90,120,160,179): 
    e=[per(d,n) for n in (50,100,200,400)];print('halving',d,[round(e[i]/e[i+1],2) for i in range(3)])
def en(a,v):return v*v/2+w0**2*(1-np.cos(a))
a,v=np.pi/2,0.;h=T0/1000
for i in range(10000):a,v=a+h*v,v-h*w0**2*np.sin(a)
print('euler 10 T0',en(a,v)/w0**2-1)
a,v=np.pi/2,0.
for i in range(10000):a,v=step(a,v,T0/100)
print('RK4 100 T0',en(a,v)/w0**2-1)
# fft vs exact Fourier: a_n = 4/n * sech(n pi K'/2K) (odd n), theta=2 asin(k cd)
for d in (90,):
    k2=np.sin(np.radians(d)/2)**2;K=ellipk(k2);Kp=ellipk(1-k2);n=2000;h=4*K/w0/n;a,v=np.radians(d),0.;A=[]
    for i in range(n):A.append(a);a,v=step(a,v,h)
    F=np.fft.rfft(A).real*2/n
    for m in (1,3,5,7):
        ex=4/m/np.cosh(m*np.pi*Kp/2/K)*(-1)**((m-1)//2)
        print('harm',m,F[m],ex,'relerr %.1e'%(abs(F[m])/abs(ex)-1),'ratio to a1',F[m]/F[1])
for k,s in [(.005,23.01491),(.1,113.81106)]:
    m=np.degrees(brentq(lambda A:k*A*A/4-(1+j0(A)-2*j0(A/2**.5)),.05,3.1));print('MR',k,m,100*(m/s-1))
kov=lambda A:(-1-j0(A)+2*j0(A/2**.5))/(j0(A)-1)-.05
print('Kovaleva',np.degrees(brentq(kov,.5,2)))
