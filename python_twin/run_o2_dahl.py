import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']: os.environ[k]='1'
import numpy as np, json, time, itertools, multiprocessing as mp
import og_exp as ex
from og_core import *
RHOS=[0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0,4.0,8.0]; LAY=[0,4,8,10,6]
def work(args):
    law,rho=args
    A=ex.amplitude(rho)
    F,sig,y0=ex.channel_info(THETA_NOM,A,nbw=law)
    nd=ex._M['ndof']; out=np.arange(nd)
    th=THETA_NOM.copy(); thl=th.copy(); thl[3]=np.log(1e7)
    D=ex.model_output(th,A,out,nbw=law)-ex.model_output(thl,A,out,nbw=law)
    U,s,_=np.linalg.svd(D,full_matrices=False)
    return law,rho,F,U[:,:2],np.linalg.norm(D)/np.linalg.norm(ex.model_output(th,A,out,nbw=law))
if __name__=='__main__':
    t0=time.time(); laws=[-1.0,-2.0]
    with mp.Pool(10) as p: res=p.map(work,[(l,r) for l in laws for r in RHOS])
    out={}
    for law,rho,F,U,dev in res: out[(law,rho)]=(F,U,dev)
    kap=np.exp(THETA_NOM[2]); res_json={}
    for law in laws:
        print('\n===== Dahl i=%g ====='%(-law))
        Fs=[out[(law,r)][0][LAY].sum(0) for r in RHOS]
        sd=np.array([ex.crlb(F)[0] for F in Fs]); sdc=np.array([1/np.sqrt(F[3,3]) for F in Fs])
        ev0,V0=np.linalg.eigh(0.5*(Fs[0]+Fs[0].T)); P0=V0[:,:2]@V0[:,:2].T
        wF=np.array([0,0,0,1.,0]); wv=np.array([0,-1/(1+kap),1,0,0])
        eF=np.linalg.norm((np.eye(5)-P0)@wF)/np.linalg.norm(wF); evv=np.linalg.norm((np.eye(5)-P0)@wv)/np.linalg.norm(wv)
        nul=int((ev0<1e-8*ev0[-1]).sum())
        print('C1: nullity=%d  misalign e_Fy=%.2e  v=%.2e'%(nul,eF,evv))
        w=[i for i,r in enumerate(RHOS) if 0.1-1e-9<=r<=0.75+1e-9]
        x=np.log([RHOS[i] for i in w]); y=np.log(sdc[w]); X=np.c_[x,np.ones_like(x)]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r_=y-X@b
        se=np.sqrt(np.sum(r_**2)/(len(x)-2)*np.linalg.inv(X.T@X)[0,0])
        print('C2: slope on [0.1,0.75] = %.2f +/- %.2f (2se)   [BW n=2: -2 pred; Dahl leading order m=1 -> -1 predicted]'%(b[0],2*se))
        print('   cond-std(lnFy) vs rho:',' '.join('%.2e'%v for v in sdc))
        rF={}
        for tau in (0.1,0.03,0.01):
            i=next((k for k,v in enumerate(sd[:,3]) if v<tau),None); rF[tau]=np.sqrt(RHOS[i-1]*RHOS[i]) if i else None
        print('Fisher boundary rho_F(tau):',{k:(round(v,3) if v else None) for k,v in rF.items()})
        U=[out[(law,r)][1] for r in RHOS]; n=len(RHOS); MAC=np.zeros((n,n))
        for i in range(n):
            for j in range(n): MAC[i,j]=np.mean(np.linalg.svd(U[i].T@U[j],compute_uv=False)**2)
        D=1-MAC; best=None
        for med in itertools.combinations(range(n),3):
            lab=np.argmin(D[:,med],axis=1); c=sum(D[i,med[lab[i]]] for i in range(n))
            if best is None or c<best[0]: best=(c,med,lab)
        lab=best[2]; first=min(i for i in range(n) if lab[i]==lab[-1]); rMAC=np.sqrt(RHOS[first-1]*RHOS[first]) if first>0 else RHOS[0]
        lo,hi=rF[0.1],rF[0.01]; ok=(lo is not None and hi is not None and min(lo,hi)-1e-9<=rMAC<=max(lo,hi)+1e-9)
        print('C3: clusters',{RHOS[i]:int(lab[i]) for i in range(n)},'\n    MAC boundary %.3f, bracket [%s, %s] -> %s'%(rMAC,lo and round(lo,3),hi and round(hi,3),'PASS' if ok else 'FAIL'))
        print('   deviatoric energy fraction:',' '.join('%.1e'%out[(law,r)][2] for r in RHOS))
        res_json[str(law)]=dict(sd=sd.tolist(),sdc=sdc.tolist(),slope=float(b[0]),se=float(se),nullity=nul,eF=float(eF),ev=float(evv),rMAC=float(rMAC),bracket=[lo,hi],labels=lab.tolist(),MAC=MAC.tolist())
    json.dump(res_json,open('o2_dahl.json','w'))
    print('\nelapsed %.0fs'%(time.time()-t0))
