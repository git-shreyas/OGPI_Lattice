import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
runs={'base':'pinn_base_s0.json','x10':'pinn_phys10_s0.json','x100':'pinn_phys100_s0.json','x1000':'pinn_phys1000_s0.json','x100, F_y bounded':'pinn_phys100b_s0.json','x100, true law given':'pinn_oracle100_s0.json'}
s12=json.load(open('pinn_phys100_s12.json')); og=[x for x in json.load(open('o4_main.json')) if x['rho']==2.0]
fig,ax=plt.subplots(1,3,figsize=(16,4.6))
for i,(lab,f) in enumerate(runs.items()):
    r=json.load(open(f))[0]; h=r['hist']; ax[0].plot([x['it'] for x in h],[x['lnFy_err'] for x in h],'o-',ms=3,label='soft PINN '+lab)
for r in s12: h=r['hist']; ax[0].plot([x['it'] for x in h],[x['lnFy_err'] for x in h],'--',c='gray',lw=1,label='soft PINN x100, seed %d'%r['seed'])
ax[0].axhline(0,c='k',lw=1); ax[0].axhline(np.median([x['lnFy_err'] for x in og if x['method']=='nn']),c='C2',lw=2,ls=':',label='operator-guided closure (final, median)')
ax[0].set_xlabel('Adam iteration'); ax[0].set_ylabel('ln F_y error'); ax[0].set_title('A  Identified slip load drifts to ~80x true'); ax[0].legend(fontsize=6.5); ax[0].grid(alpha=.3)
for i,(lab,f) in enumerate(runs.items()):
    r=json.load(open(f))[0]; h=r['hist']; ax[1].semilogy([x['it'] for x in h],[x['eom'] for x in h],'-',label=lab); 
ax[1].set_xlabel('Adam iteration'); ax[1].set_ylabel('scaled EOM residual (mean square)'); ax[1].set_title('B  Physics residual decreases anyway'); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3,which='both')
labs=['OG closure\n(5 seeds)','soft PINN\nx100 (3 seeds)','soft PINN\nall 6 variants\n(seed 0)']
vals=[[x['heldout'] for x in og if x['method']=='nn'],[json.load(open('pinn_phys100_s0.json'))[0]['heldout']]+[r['heldout'] for r in s12],[json.load(open(f))[0]['heldout'] for f in runs.values()]]
for i,v in enumerate(vals): ax[2].scatter(np.full(len(v),i),v,s=40,c=['C2','C3','C3'][i],alpha=.8)
ax[2].set_yscale('log'); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(labs,fontsize=8); ax[2].set_ylabel('held-out relative error (exact simulator)'); ax[2].set_title('C  Held-out error at rho = 2'); ax[2].grid(alpha=.3,which='both')
plt.tight_layout(); plt.savefig('../results/ogpi_O4_softpinn.png',dpi=130); print('saved')
