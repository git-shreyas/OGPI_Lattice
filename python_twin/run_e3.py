import numpy as np, time, json, multiprocessing as mp
import og_exp as ex
from og_core import *
S5=[0,4,8,10,6]
KB=[1e2,1e3,3e3,1e4,3e4]; RHOS=[0.75,2.0]
def task(args):
    rho,kbd=args
    A=ex.amplitude(rho); bnd=[(8,kbd),(10,kbd)]
    # data generated at the SAME dt as the model, so the only model error is the omitted boundary springs
    y_b=ex.model_output(THETA_NOM,A,S5,boundary=bnd)             # data with boundary
    y_0=ex.model_output(THETA_NOM,A,S5)                          # model without boundary at theta*
    Yfull=ex.model_output(THETA_NOM,A,list(range(12)))
    sig=ex.noise_sigma(Yfull)[S5][:,None]
    f=lambda th: ex.model_output(th,A,S5)
    J=ex.jac_fd(f,THETA_NOM,range(5))                            # (5*nt) x 5, channel-major
    Jw=J/np.repeat(sig[:,0],y_0.shape[1])[:,None]
    dy=((y_b-y_0)/sig).ravel()
    pred=np.linalg.solve(Jw.T@Jw,Jw.T@dy)                        # first-order bias formula
    sv=np.linalg.svd(Jw,compute_uv=False)
    bound=np.linalg.norm(dy)/sv.min()                            # ||bias|| <= ||dy_w|| / sigma_min(J_w)
    def resid(th): return ((ex.model_output(th,A,S5)-y_b)/sig).ravel()
    th,cost,nsim,it=ex.lm_fit(resid,THETA_NOM,range(5),maxit=60)
    act=th-THETA_NOM
    return dict(rho=rho,kbd=kbd,pred=pred.tolist(),act=act.tolist(),dy_norm=float(np.linalg.norm(dy)),smin=float(sv.min()),smax=float(sv.max()),bound=float(bound),cost=float(cost),it=it)
if __name__=='__main__':
    t0=time.time(); jobs=[(r,k) for r in RHOS for k in KB]
    with mp.Pool(6) as p: res=p.map(task,jobs,chunksize=1)
    json.dump(res,open('e3_results.json','w'))
    print('elapsed %.1fs'%(time.time()-t0))
    for r in res:
        pr=np.array(r['pred']); ac=np.array(r['act'])
        print('rho=%.2f  kbd=%.0e  ||dy_w||=%.1f  sigma_min=%.2e  bound=%.2e  | |pred|=%.3e |actual|=%.3e  rel.dev=%.3f  corr=%.4f'%(r['rho'],r['kbd'],r['dy_norm'],r['smin'],r['bound'],np.linalg.norm(pr),np.linalg.norm(ac),np.linalg.norm(pr-ac)/max(np.linalg.norm(ac),1e-30),np.corrcoef(pr,ac)[0,1]))
        print('      predicted bias [lnsc lnsb lnkap lnFy lnxi] =',np.array2string(pr,precision=4,suppress_small=True))
        print('      actual    bias                          =',np.array2string(ac,precision=4,suppress_small=True))
