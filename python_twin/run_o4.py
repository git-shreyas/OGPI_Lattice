import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']: os.environ[k]='1'
import numpy as np, json, time, sys, multiprocessing as mp
import og_exp_nn as ex
from og_nn import *
S5=[0,4,8,10,6]; ALL=list(range(12)); UNM=[i for i in ALL if i not in S5]; OFF_H=0.37; NW=25
def law_of(method,p):
    if method=='oracle': return np.array([2.0])
    if method=='dahl': return np.array([-1.0])
    return np.r_[0.0,p[1:1+NW]]
def theta_of(p):
    th=THETA_NOM.copy(); th[3]=p[0]; return th
def sim(args):
    method,p,A,outidx,off=args
    return ex.model_output(theta_of(p),A,outidx,off=off,nbw=law_of(method,p))
def lm(method,p0,A,Yd,sig,pool,maxit=40,ridge=1e-2,verbose=False):
    free=[0] if method!='nn' else list(range(1+NW))
    p=p0.copy(); lam=1e-2; sg=sig[S5][:,None]
    def res(pp,Ym):  # residual vector incl. ridge on NN weights
        r=((Ym-Yd)/sg).ravel()
        if method=='nn': r=np.r_[r,np.sqrt(ridge)*pp[1:]]
        return r
    r=res(p,sim((method,p,A,S5,0.0))); cost=0.5*r@r; nsim=1; hist=[cost]
    for it in range(maxit):
        h=1e-3; tasks=[(method,p+np.eye(len(p))[k]*h,A,S5,0.0) for k in free]
        Ys=pool.map(sim,tasks); nsim+=len(free)
        J=np.array([ (res(p+np.eye(len(p))[k]*h,Ys[i])-r)/h for i,k in enumerate(free)]).T
        g=J.T@r; H=J.T@J; ok=False
        for _ in range(8):
            dp=-np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H),1e-9)),g)
            pn=p.copy(); pn[free]+=dp; pn[1:]=np.clip(pn[1:],-6,6) if method=='nn' else pn[1:]
            rn=res(pn,sim((method,pn,A,S5,0.0))); nsim+=1; cn=0.5*rn@rn
            if np.isfinite(cn) and cn<cost: p,r,cost=pn,rn,cn; lam=max(lam/3,1e-8); ok=True; break
            lam*=4
        hist.append(cost)
        if not ok or (hist[-2]-hist[-1])<1e-6*hist[-2]: break
    return p,cost,nsim,it+1,hist
def evaluate(method,p,rho,pool):
    out={}
    for tag,(off,mult) in {'heldout':(OFF_H,1.0),'x2amp':(OFF_H,2.0)}.items():
        Ah=ex.amplitude(rho,off)*mult; Yt=ex.truth_data(THETA_NOM,Ah,off=off); Yp=sim((method,p,Ah,ALL,off))
        out[tag]=float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)); out[tag+'_unmeasured']=float(np.linalg.norm((Yp-Yt)[UNM])/np.linalg.norm(Yt[UNM]))
    return out
if __name__=='__main__':
    rhos=[float(x) for x in sys.argv[1].split(',')]; seeds=[int(x) for x in sys.argv[2].split(',')]; tag=sys.argv[3]
    pool=mp.Pool(10); res=[]; t0=time.time()
    for rho in rhos:
        for seed in seeds:
            rng=np.random.default_rng(1000+seed); A=ex.amplitude(rho); Yc=ex.truth_data(THETA_NOM,A); sig=ex.noise_sigma(Yc)
            Yd=(Yc+sig[:,None]*rng.standard_normal(Yc.shape))[S5]
            dFy=rng.choice([-1,1])*rng.uniform(0.15,0.35); w0=rng.normal(0,0.1,NW)
            for method in ('oracle','dahl','nn'):
                p0=np.r_[THETA_NOM[3]+dFy, w0 if method=='nn' else []]
                t1=time.time(); p,cost,nsim,it,hist=lm(method,p0,A,Yd,sig,pool); ev=evaluate(method,p,rho,pool)
                rec=dict(method=method,rho=rho,seed=seed,lnFy_err=float(p[0]-THETA_NOM[3]),cost=float(cost),cost_floor=float(0.5*Yd.size),nsim=nsim,it=it,secs=time.time()-t1,w=p[1:].tolist(),**ev)
                res.append(rec); print('rho=%.1f seed=%d %-6s lnFy err %+.3f  cost/floor %.3f  heldout %.2e  x2amp %.2e  (%d it, %.0fs)'%(rho,seed,method,rec['lnFy_err'],cost/rec['cost_floor'],ev['heldout'],ev['x2amp'],it,rec['secs']),flush=True)
                json.dump(res,open('o4_%s.json'%tag,'w'))
    print('elapsed %.1f min'%((time.time()-t0)/60))
