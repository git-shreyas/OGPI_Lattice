import numpy as np, time, json, multiprocessing as mp
import og_exp as ex
from og_core import *
S5=[0,4,8,10,6]; ALL=list(range(12))
NST=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 30
RHO_LOW,RHO_HIGH=0.3,3.0
T1=2.0
A_LO=ex.amplitude(RHO_LOW); A_HI=ex.amplitude(RHO_HIGH)
agf=lambda t: ex.ramp_ag(t,A_LO,A_HI)
agf1=lambda t: ex.ramp_ag(t,A_LO,A_HI)        # stage 1 uses only [0,T1] (amplitude constant A_LO there)
def task(args):
    method,seed=args
    rng=np.random.default_rng(5000+seed)
    th0=THETA_NOM+rng.choice([-1,1],5)*rng.uniform(0.3,1.0,5)
    th0=np.clip(th0,ex.LO,ex.HI)
    Yc=ex.truth_data(THETA_NOM,1.0,ag_fun=agf); sig=ex.noise_sigma(Yc)
    Yd=(Yc+sig[:,None]*rng.standard_normal(Yc.shape))[S5]
    nsim_total=0
    thA=th0.copy()
    if method=='staged':
        # Stage 1: stick-regime segment [0,T1]: only the series stiffness, s_c and xi are identifiable.
        Yc1=ex.truth_data(THETA_NOM,1.0,ag_fun=agf,T=T1)
        rng1=np.random.default_rng(9000+seed)
        Yd1=(Yc1+sig[:,None]*rng1.standard_normal(Yc1.shape))[S5]
        base=th0.copy(); base[2]=np.log(1e3); base[3]=np.log(1e6)           # joint effectively rigid, slip load huge
        r1=lambda th: ((ex.model_output(th,1.0,S5,ag_fun=agf,T=T1)-Yd1)/sig[S5][:,None]).ravel()
        th1,c1,ns1,it1=ex.lm_fit(r1,base,[0,1,4],maxit=40)
        nsim_total+=ns1*(T1/ex.CFG['T'])                                      # cost in full-record equivalents
        # series stiffness of the stage-1 result: s_b,eff ; restore with the INITIAL kappa guess
        kap0=np.exp(th0[2]); sb_eff=np.exp(th1[1])*1e3/(1+1e3)               # effective series factor (kappa=1e3)
        sb_new=sb_eff*(1+kap0)/kap0
        thA=th0.copy(); thA[0]=th1[0]; thA[1]=np.log(sb_new); thA[4]=th1[4]
    r2=lambda th: ((ex.model_output(th,1.0,S5,ag_fun=agf)-Yd)/sig[S5][:,None]).ravel()
    th,cost,ns2,it=ex.lm_fit(r2,thA,range(5),maxit=60)
    nsim_total+=ns2
    err=th-THETA_NOM
    return dict(method=method,seed=seed,theta=th.tolist(),err=err.tolist(),cost=float(cost),cost_equiv_sims=float(nsim_total),it=it,theta0=th0.tolist())
if __name__=='__main__':
    t0=time.time(); jobs=[(m,s) for m in ('simultaneous','staged') for s in range(NST)]
    with mp.Pool(10) as p: res=p.map(task,jobs,chunksize=1)
    json.dump(res,open('e5_results.json','w'))
    print('elapsed %.1f min'%((time.time()-t0)/60))
    for meth in ('simultaneous','staged'):
        R=[r for r in res if r['method']==meth]
        E=np.array([r['err'] for r in R]); C=np.array([r['cost'] for r in R])
        ok=(np.abs(E).max(1)<0.05); okc=C<1.05*np.min([r['cost'] for r in res])+50
        print('%-12s: success (all |ln err|<0.05) %d/%d ; reached best cost %d/%d ; median cost-equivalent sims %.0f ; median final cost %.0f'%(meth,ok.sum(),len(R),okc.sum(),len(R),np.median([r['cost_equiv_sims'] for r in R]),np.median(C)))
        bad=[(r['seed'],np.round(r['err'],2).tolist()) for r in R if np.abs(r['err']).max()>=0.05][:4]
        print('    failures (first few):',bad)
