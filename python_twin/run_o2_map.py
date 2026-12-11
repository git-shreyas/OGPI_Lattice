import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']: os.environ[k]='1'
import numpy as np, json, time, multiprocessing as mp, og_exp as ex
from og_core import *
RH=[0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0,4.0,8.0]; TS=[1.0,2.0,4.0,8.0]; LAY=[0,4,8,10,6]
def work(a):
    law,T,rho=a; ex.CFG['T']=T; ex._AMP_CACHE.clear()
    A=ex.amplitude(rho); F,_,_=ex.channel_info(THETA_NOM,A,nbw=law); Fs=F[LAY].sum(0)
    return law,T,rho,np.sqrt(np.diag(np.linalg.pinv(Fs))).tolist()
if __name__=='__main__':
    t0=time.time(); jobs=[(l,T,r) for l in (2.0,-1.0) for T in TS for r in RH]
    with mp.Pool(10) as p: R=p.map(work,jobs)
    res={}
    for law,T,rho,sd in R: res.setdefault(str(law),{}).setdefault(str(T),{})[str(rho)]=sd
    json.dump(res,open('o2_map.json','w'))
    # check: noise enters as pure scaling (sd proportional to noise level) -> verify with level 0.1 at one point
    ex.CFG['T']=4.0; ex._AMP_CACHE.clear(); A=ex.amplitude(1.0)
    F3,_,_=ex.channel_info(THETA_NOM,A,nbw=2.0,sig_level=0.03); F10,_,_=ex.channel_info(THETA_NOM,A,nbw=2.0,sig_level=0.10)
    s3=np.sqrt(np.diag(np.linalg.pinv(F3[LAY].sum(0)))); s10=np.sqrt(np.diag(np.linalg.pinv(F10[LAY].sum(0))))
    print('noise scaling check (BW,rho=1,T=4): sd(0.10)/sd(0.03) =',np.round(s10/s3,4),' expected',round(0.10/0.03,4))
    for law,name in (('2.0','Bouc-Wen n=2'),('-1.0','Dahl i=1')):
        print('\n%s: sd(ln F_y), S5 layout, noise 3%%'%name); print('  T[s] '+' '.join('%8.2f'%r for r in RH))
        for T in TS: print('  %4.0f '%T+' '.join('%8.1e'%res[law][str(T)][str(r)][3] for r in RH))
        print('  Fisher boundary rho_F (first rho with sd(lnFy)<tau) for tau=0.03 (geometric mid-point), by T and noise level:')
        for T in TS:
            line='  T=%g: '%T
            for lev in (0.01,0.03,0.10):
                sdv=[res[law][str(T)][str(r)][3]*lev/0.03 for r in RH]
                i=next((k for k,v in enumerate(sdv) if v<0.03),None)
                line+=' noise %.0f%%: %s'%(lev*100,('<=%.2f'%RH[0]) if i==0 else ('%.2f'%np.sqrt(RH[i-1]*RH[i]) if i else '>8'))
            print(line)
    print('elapsed %.0fs'%(time.time()-t0))
