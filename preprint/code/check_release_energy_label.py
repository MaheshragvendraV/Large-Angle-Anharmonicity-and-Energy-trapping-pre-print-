"""Appendix D, last paragraph: release angle when states are labelled by total energy. Usage: python check_release_energy_label.py 6000"""
import numpy as np,sys
w0=np.sqrt(9.81);T0=2*np.pi/w0;kp=.05*w0**2
Q=float(sys.argv[1]);g=w0/Q;h=T0/400
th=np.linspace(89,91,16);y=np.zeros((4,16));y[0]=np.radians(th)
def f(y):
    a,b,u,v=y;s=kp*(a-b);return np.array([u,v,-w0**2*np.sin(a)-s-g*u,-w0**2*np.sin(b)+s-g*v])
R=np.full(16,np.nan);t=0
while np.isnan(R).any() and t<1.2*Q:
    k1=f(y);k2=f(y+h/2*k1);k3=f(y+h/2*k2);k4=f(y+h*k3);y=y+h/6*(k1+2*k2+2*k3+k4);t+=h
    a,b,u,v=y;E2=v*v/2+w0**2*(1-np.cos(b));E=E2+u*u/2+w0**2*(1-np.cos(a))+kp/2*(a-b)**2
    n=(E2>.5*E)&np.isnan(R);R[n]=E[n]
from scipy.optimize import brentq
from scipy.special import ellipe
def pred(d):
    r=np.radians(d);L=(w0**2*(1-np.cos(r))+kp*r*r/2)/8/kp;A0=np.pi-2*ellipe(4/L**2)
    al=brentq(lambda a:2*(a-np.sin(a))-A0,1e-9,np.pi);return np.degrees(np.arccos(1-8*kp*2/(1+np.cos(al))/w0**2))
s=np.degrees(np.arccos(1-R/w0**2));p=np.array([pred(x) for x in th])
print('Q',Q,'sim mean %.3f sd %.3f pred90 %.3f mean(pred-sim) %.3f'%(s.mean(),s.std(ddof=1),pred(90),(p-s).mean()),'t',t)
