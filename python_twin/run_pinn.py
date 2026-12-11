import sys, json, time, numpy as np
import pinn_soft as ps, og_exp_nn as ex
from og_nn import *
CONF = {'base':dict(w=(1,1,1,1),lr0=2e-3,lr1=1e-4,width=96,depth=3),
        'phys10':dict(w=(10,10,10,1),lr0=2e-3,lr1=1e-4,width=96,depth=3),
        'data10':dict(w=(1,1,1,10),lr0=2e-3,lr1=1e-4,width=96,depth=3),
        'phys100':dict(w=(100,100,100,1),lr0=2e-3,lr1=1e-4,width=96,depth=3),
        'phys1000':dict(w=(1000,1000,1000,1),lr0=2e-3,lr1=1e-4,width=96,depth=3),
        'phys100b':dict(w=(100,100,100,1),lr0=2e-3,lr1=1e-4,width=96,depth=3,fy_bound=2.0),
        'oracle100':dict(w=(100,100,100,1),lr0=2e-3,lr1=1e-4,width=96,depth=3,law='bw'),
        'wide':dict(w=(1,1,1,1),lr0=1e-3,lr1=5e-5,width=192,depth=4)}
if __name__=='__main__':
    rho=float(sys.argv[1]); seeds=[int(x) for x in sys.argv[2].split(',')]; iters=int(sys.argv[3]); conf=sys.argv[4]; tag=sys.argv[5]
    res=[]
    for seed in seeds:
        r=ps.train(rho,seed,iters=iters,log=2000,tag='%s s%d'%(conf,seed),**CONF[conf])
        p=r['p']; Yd=r['Yd']; sigS=ex.noise_sigma(ex.truth_data(THETA_NOM,r['A']))[ps.S5]
        Ysim=ps.sim_np(p,r['A'],ps.S5); cost=0.5*float((((Ysim-Yd)/sigS[:,None])**2).sum()); floor=0.5*Yd.size
        ev=ps.evaluate_sim(p,rho)
        rec=dict(method='soft_pinn_'+conf,rho=rho,seed=seed,lnFy_err=float(p[0]-THETA_NOM[3]),cost=cost,cost_floor=floor,secs=r['secs'],iters=iters,w=p[1:].tolist(),hist=r['hist'],**ev)
        res.append(rec); print('RESULT rho=%.1f seed=%d %s: lnFy err %+.3f  sim-cost/floor %.2f  heldout %.2e  x2amp %.2e  (%.0fs)'%(rho,seed,conf,rec['lnFy_err'],cost/floor,ev['heldout'],ev['x2amp'],r['secs']),flush=True)
        json.dump(res,open('pinn_%s.json'%tag,'w'))
