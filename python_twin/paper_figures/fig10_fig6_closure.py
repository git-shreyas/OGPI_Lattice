"""Figure 10 of the paper (fig6_closure.pdf): neural closure against the oracle and the misspecified (Dahl) law on the
12-DOF lattice, panels (a)-(c) held-out error, error at 2x amplitude and |ln F_y error|, panels (d)-(f) learned rate
factor h(z, s) of the best of five fits at rho = 0.5, 2 and 5. Plot code from the figure block of sum_o4.py at journal
size (load only, the table print-out is left out). sum_o4.py reads the same file under its earlier name o4_main.json.
Input: results_o4_main.json. Output: paper_figures/out/fig6_closure.pdf.
Run from python_twin/:  python paper_figures/fig10_fig6_closure.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUTD = 'paper_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FIGH, TOP, BOT = 5.3, 0.935, 0.075          # figure height [in]; top and bottom of the panel block (figure fraction)
R=json.load(open('results_o4_main.json')); rhos=[0.5,2.0,5.0]; M=['oracle','dahl','nn']; names={'oracle':'Oracle (true law, fit $F_y$)','dahl':'Misspecified (Dahl, fit $F_y$)','nn':'Neural closure (fit $F_y$ + 25 weights)'}
col={'oracle':'C2','dahl':'C1','nn':'C0'}
def hnn(P,z,s):
    o=P[25]+sum(P[19+k]*np.tanh(P[1+2*k]*z+P[2+2*k]*s+P[13+k]) for k in range(6)); return (1-s*z)*np.exp(1.5*np.tanh(z*o/1.5))
def hbw(z,s,n=2.0): return 1-np.abs(z)**n*(0.5*np.sign(s*z)+0.5)
z=np.linspace(-0.95,0.95,200)
FS = 8.5
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'axes.linewidth': 0.6, 'grid.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25,
                     'legend.handlelength': 1.8, 'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.3, 'axes.titlepad': 3.0, 'pdf.fonttype': 42})
fig,ax=plt.subplots(3,2,figsize=(6.4,FIGH)); ax=ax.ravel(); LW2, LW1, S = 1.3, 0.8, 14
for k,key,t in ((0,'heldout','Held-out error (same ρ, new record)'),(1,'x2amp','Error at 2× amplitude (extrapolation)'),(2,'lnFy_err','|ln $F_y$ error|')):
    for j,m in enumerate(M):
        for i,rho in enumerate(rhos):
            v=[abs(x[key]) for x in R if x['rho']==rho and x['method']==m]; ax[k].scatter(np.full(len(v),i+(j-1)*0.22),v,c=col[m],s=S,alpha=.8,label=names[m] if i==0 else None)
    ax[k].set_yscale('log'); ax[k].set_xticks(range(3)); ax[k].set_xticklabels(['ρ=0.5','ρ=2','ρ=5']); ax[k].set_title('('+chr(97+k)+') '+t); ax[k].grid(alpha=.3,which='both')
    ax[k].set_ylabel(('held-out error','error at\n2× amplitude','|ln $F_y$ error|')[k])  # quantity as stated in the panel title
hA, lA = ax[0].get_legend_handles_labels()
for k,rho in enumerate(rhos):
    cand=[x for x in R if x['rho']==rho and x['method']=='nn']; best=min(cand,key=lambda x:x['cost']); P=np.r_[0.0,best['w']]
    for s,ls in ((1,'-'),(-1,'--')):
        ax[3+k].plot(z,hbw(z,s),'k'+ls,lw=LW2,label='truth (Bouc-Wen n=2), s=%+d'%s); ax[3+k].plot(z,hnn(P,z,float(s)),'C0'+ls,lw=LW2,label='learned closure, s=%+d'%s)
        ax[3+k].plot(z,1-s*z,color='C1',ls=ls,lw=LW1,alpha=.7,label='start (Dahl), s=%+d'%s if s==1 else None)
    ax[3+k].set_xlabel('hysteretic variable z'); ax[3+k].set_ylabel('rate factor h(z, s)'); ax[3+k].set_title('(%s) Learned closure, ρ=%g (best of 5 fits)'%(chr(100+k),rho)); ax[3+k].grid(alpha=.3)
hD, lD = ax[3].get_legend_handles_labels()
plt.tight_layout(rect=(0, BOT, 1, TOP), h_pad=0.6, pad=0.2)
from matplotlib.ticker import MultipleLocator
for a_ in ax[3:]: a_.yaxis.set_major_locator(MultipleLocator(0.5))
fig.legend(hA, lA, loc='lower center', ncol=2, bbox_to_anchor=(0.5, TOP), frameon=False, columnspacing=1.2)
fig.legend(hD, lD, loc='upper center', ncol=3, bbox_to_anchor=(0.5, BOT), frameon=False, columnspacing=1.0)
plt.savefig(OUTD+'fig6_closure.pdf', bbox_inches='tight')
print('saved fig6_closure')
