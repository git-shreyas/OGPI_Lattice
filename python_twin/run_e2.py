import numpy as np, time, json, multiprocessing as mp, sys
import og_exp as ex
from og_core import *
S5=[0,4,8,10,6]; ALL=list(range(12)); UNM=[i for i in ALL if i not in S5]
RHOS=[0.5,2.0,5.0]; NMC=int(sys.argv[1]) if len(sys.argv)>1 else 40
OFF_H=0.37
LIN_FIXED=np.array([0,0,np.log(1e4),np.log(1e7),0])

def task(args):
    cls,rho,seed=args
    rng=np.random.default_rng(1000+seed)
    A=ex.amplitude(rho); Yc=ex.truth_data(THETA_NOM,A); sig=ex.noise_sigma(Yc)
    Yd=(Yc+sig[:,None]*rng.standard_normal(Yc.shape))[S5]
    sgn=rng.choice([-1,1],5)*rng.uniform(0.15,0.35,5)
    th0=THETA_NOM+sgn
    if cls=='H':
        free=[0,1,2,3,4]; base=th0.copy()
    else:
        free=[0,1,4]; base=th0.copy(); base[2]=LIN_FIXED[2]; base[3]=LIN_FIXED[3]
    def resid(th): return ((ex.model_output(th,A,S5)-Yd)/sig[S5][:,None]).ravel()
    th,cost,nsim,it=ex.lm_fit(resid,base,free,maxit=40)
    # held-out records
    out={}
    for tag,(off,mult) in {'heldout':(OFF_H,1.0),'x2amp':(OFF_H,2.0)}.items():
        Ah=ex.amplitude(rho,off)*mult
        Yt=ex.truth_data(THETA_NOM,Ah,off=off)
        Yp=ex.model_output(th,Ah,ALL,off=off)
        out[tag]=float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt))
        out[tag+'_unmeasured']=float(np.linalg.norm((Yp-Yt)[UNM])/np.linalg.norm(Yt[UNM]))
    return dict(cls=cls,rho=rho,seed=seed,theta=th.tolist(),cost=float(cost),nsim=nsim,it=it,**out)

if __name__=='__main__':
    t0=time.time()
    jobs=[(c,r,s) for c in ('H','L') for r in RHOS for s in range(NMC)]
    with mp.Pool(10) as p: res=p.map(task,jobs,chunksize=1)
    json.dump(res,open('e2_results.json','w'))
    print('elapsed %.1f min'%((time.time()-t0)/60))
    for rho in RHOS:
        # CRLB for reference
        F,sig,_=ex.channel_info(THETA_NOM,ex.amplitude(rho)); sd,_=ex.crlb(F[S5].sum(0))
        print('\n=== rho=%.1f   (N=%d noise realisations, noise 3%%, layout S5) ==='%(rho,NMC))
        for cls in ('H','L'):
            R=[r for r in res if r['cls']==cls and r['rho']==rho]
            Th=np.array([r['theta'] for r in R]); err=Th-THETA_NOM
            print(' model %s: mean err (ln) %s'%(cls,np.round(err.mean(0),4)))
            print('          std (ln)      %s'%(np.round(err.std(0,ddof=1),4)))
            print('          held-out rel err: median %.3e  (unmeasured DOFs %.3e);  2x amplitude: median %.3e  (max %.3e)'%(np.median([r['heldout'] for r in R]),np.median([r['heldout_unmeasured'] for r in R]),np.median([r['x2amp'] for r in R]),max(r['x2amp'] for r in R)))
            print('          LM iterations median %d, sims median %d, final cost median %.0f'%(np.median([r['it'] for r in R]),np.median([r['nsim'] for r in R]),np.median([r['cost'] for r in R])))
        print(' CRLB std (ln):  %s'%np.array2string(sd,precision=4))
