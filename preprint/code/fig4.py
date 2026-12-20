import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.special import j0; from scipy.optimize import brentq
import sys; 
exec(open('calc.py').read().split('print("k sim')[0])
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9,'axes.linewidth':0.8})
ks=np.array(sorted(sim)); s=np.array([sim[k] for k in ks])
kk=np.linspace(0.003,0.105,60)
mr=lambda k: np.degrees(brentq(lambda A:k*A*A/4-(1+j0(A)-2*j0(A/np.sqrt(2))),0.05,3.1))
cub=np.array([cubic(k) for k in kk]); e5=np.array([eq5(k) for k in kk]); m=np.array([mr(k) for k in kk]); er=np.array([erule(k) for k in kk])
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
a=ax[0]
a.plot(kk,cub,'--',c='0.45',label=r'cubic, $\sqrt{32\Delta\omega/\omega_0}$')
a.plot(kk,e5,'-',c='tab:blue',label='energy–action, Eq. (5)')
a.plot(kk,m,'-.',c='tab:green',label='Manevitch–Romeo')
a.plot(kk,er,':',c='k',lw=1.4,label='energy rule, Eq. (6)')
a.plot(ks,s,'o',mfc='none',mec='tab:red',ms=5,label='RK4 simulation')
a.set_xlabel(r'coupling $\kappa/\omega_0^2$'); a.set_ylabel(r'threshold $\theta_c$ (deg)'); a.legend(fontsize=6.5,frameon=False,loc='upper left')
a.text(-0.2,1.0,'(a)',transform=a.transAxes,fontweight='bold')
b=ax[1]
E5=np.array([eq5(k) for k in ks]); M=np.array([mr(k) for k in ks]); ER=np.array([erule(k) for k in ks]); C=np.array([cubic(k) for k in ks])
for y,st,c,l in [(C,'s--','0.45','cubic'),(E5,'o-','tab:blue','energy–action'),(M,'^-.','tab:green','Manevitch–Romeo'),(ER,'d:','k','energy rule')]:
    err=np.abs(y/s-1)*100; err=np.maximum(err,1e-4)
    b.loglog(ks,err,st,c=c,ms=3.5,lw=1,label=l)
b.set_xlabel(r'coupling $\kappa/\omega_0^2$'); b.set_ylabel(r'$|\theta_c^{\rm theory}-\theta_c^{\rm sim}|/\theta_c^{\rm sim}$ (%)')
b.legend(fontsize=6.5,frameon=False,loc='center left',bbox_to_anchor=(0.02,0.36)); b.text(-0.25,1.0,'(b)',transform=b.transAxes,fontweight='bold')
b.set_ylim(5e-5,30)
fig.tight_layout(); fig.savefig('../figures/fig4_threshold.pdf'); fig.savefig('../figures/fig4_threshold.png',dpi=150)
print('done', ER/s*100-100)
