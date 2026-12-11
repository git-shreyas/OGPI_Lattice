import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']: os.environ[k]='1'
import numpy as np, json, multiprocessing as mp, og_exp as ex
from og_core import *
RH=np.array([0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0,4.0,8.0]); LAY=[0,4,8,10,6]
def work(a):
    law,rho=a; A=ex.amplitude(rho); F,_,_=ex.channel_info(THETA_NOM,A,nbw=law); return law,rho,F[LAY].sum(0)
if __name__=='__main__':
    with mp.Pool(10) as p: R=p.map(work,[(l,r) for l in (-1.0,-2.0) for r in RH])
    F1=np.load('e1_F.npy'); out={}
    out['2.0']=[F1[0,b][LAY].sum(0) for b in range(10)]; out['4.0']=[F1[1,b][LAY].sum(0) for b in range(10)]
    for l in (-1.0,-2.0): out[str(l)]=[x[2] for x in R if x[0]==l]
    w=(RH>=0.1)&(RH<=0.75)
    print('Fisher spectrum scaling on rho in [0.1,0.75]   (prediction: lambda_min ~ rho^(2m), m=n for BW, m=1 for Dahl; kappa ~ rho^(-2m))')
    print('%-10s %6s  %-18s %-18s  %-s'%('law','m','slope lambda_min','slope kappa','kappa at rho=0.1 / 0.75 / 2'))
    res={}
    for law,m,name in (('2.0',2,'BW n=2'),('4.0',4,'BW n=4'),('-1.0',1,'Dahl i=1'),('-2.0',1,'Dahl i=2')):
        ev=np.array([np.linalg.eigvalsh(0.5*(F+F.T)) for F in out[law]]); lmin=ev[:,0]; kap=ev[:,-1]/np.maximum(ev[:,0],1e-300)
        # smallest *positive* eigenvalues can be dominated by roundoff; use 2nd-smallest as well
        l2=ev[:,1]
        s1=np.polyfit(np.log(RH[w]),np.log(np.maximum(lmin[w],1e-300)),1)[0]; s2=np.polyfit(np.log(RH[w]),np.log(l2[w]),1)[0]; sk=np.polyfit(np.log(RH[w]),np.log(kap[w]),1)[0]
        print('%-10s %6d  %-18.2f %-18.2f  %.1e / %.1e / %.1e   (2nd-smallest slope %.2f, pred +%d)'%(name,m,s1,sk,kap[0],kap[4],kap[7],s2,2*m))
        res[name]=dict(lmin=lmin.tolist(),l2=l2.tolist(),kappa=kap.tolist(),slope_lmin=float(s1),slope_l2=float(s2),slope_kappa=float(sk))
    json.dump(res,open('cond_results.json','w'))
    # linearised gradient descent: iterations to reduce the error along every eigen-direction by 1e-3, step 1/lambda_max (quadratic model)
    print('\nLinearised GD iterations (step 1/lambda_max) to contract the slowest direction by 1e-3: N = ln(1e3) * kappa')
    for name in res: print('  %-9s'%name,' '.join('%.1e'%(np.log(1e3)*k) for k in res[name]['kappa']))
