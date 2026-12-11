import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open('results_o4_main.json')); rhos=[0.5,2.0,5.0]; M=['oracle','dahl','nn']; names={'oracle':'Oracle (true law, fit F_y)','dahl':'Misspecified (Dahl, fit F_y)','nn':'Neural closure (fit F_y + 25 weights)'}
col={'oracle':'C2','dahl':'C1','nn':'C0'}
print('median over 5 noise realisations (min..max)   truth = Bouc-Wen n=2; closure starts from Dahl')
print('%-4s %-8s %-26s %-26s %-26s %s'%('rho','method','held-out rel. error','2x-amplitude rel. error','|ln F_y error|','cost/floor  (fits with cost/floor > 1.5)'))
for rho in rhos:
    for m in M:
        r=[x for x in R if x['rho']==rho and x['method']==m]; f=lambda k: np.array([abs(x[k]) if k=='lnFy_err' else x[k] for x in r])
        fmt=lambda a:'%.2e (%.1e..%.1e)'%(np.median(a),a.min(),a.max())
        cf=np.array([x['cost']/x['cost_floor'] for x in r])
        print('%-4.1f %-8s %-26s %-26s %-26s %.2f  (%d of %d)'%(rho,m,fmt(f('heldout')),fmt(f('x2amp')),fmt(f('lnFy_err')),np.median(cf),int((cf>1.5).sum()),len(r)))
# learned closure vs truth
def hnn(P,z,s):
    o=P[25]+sum(P[19+k]*np.tanh(P[1+2*k]*z+P[2+2*k]*s+P[13+k]) for k in range(6)); return (1-s*z)*np.exp(1.5*np.tanh(z*o/1.5))
def hbw(z,s,n=2.0): return 1-np.abs(z)**n*(0.5*np.sign(s*z)+0.5)
z=np.linspace(-0.95,0.95,200)
fig,ax=plt.subplots(2,3,figsize=(15,8.2)); ax=ax.ravel()
for k,key,t in ((0,'heldout','Held-out error (same ρ, new record)'),(1,'x2amp','Error at 2x amplitude (extrapolation)'),(2,'lnFy_err','|ln F_y error|')):
    for j,m in enumerate(M):
        for i,rho in enumerate(rhos):
            v=[abs(x[key]) for x in R if x['rho']==rho and x['method']==m]; ax[k].scatter(np.full(len(v),i+(j-1)*0.22),v,c=col[m],s=28,alpha=.8,label=names[m] if i==0 else None)
    ax[k].set_yscale('log'); ax[k].set_xticks(range(3)); ax[k].set_xticklabels(['ρ=0.5','ρ=2','ρ=5']); ax[k].set_title(chr(65+k)+'  '+t); ax[k].grid(alpha=.3,which='both')
ax[0].legend(fontsize=7,loc='upper right')
for k,rho in enumerate(rhos):
    cand=[x for x in R if x['rho']==rho and x['method']=='nn']; best=min(cand,key=lambda x:x['cost']); P=np.r_[0.0,best['w']]
    for s,ls in ((1,'-'),(-1,'--')):
        ax[3+k].plot(z,hbw(z,s),'k'+ls,lw=2,label='truth (Bouc-Wen n=2), s=%+d'%s); ax[3+k].plot(z,hnn(P,z,float(s)),'C0'+ls,lw=2,label='learned closure, s=%+d'%s)
        ax[3+k].plot(z,1-s*z,color='C1',ls=ls,lw=1,alpha=.7,label='start (Dahl), s=%+d'%s if s==1 else None)
    ax[3+k].set_xlabel('hysteretic variable z'); ax[3+k].set_ylabel('rate factor h(z, s)'); ax[3+k].set_title('%s  Learned closure, ρ=%g (best of 5 fits)'%(chr(68+k),rho)); ax[3+k].grid(alpha=.3)
ax[3].legend(fontsize=7)
plt.tight_layout(); plt.savefig('../results/ogpi_O4_closure.png',dpi=130)
