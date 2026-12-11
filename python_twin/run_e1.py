import numpy as np, time, json, multiprocessing as mp
import og_exp as ex
from og_core import *
RHOS=[0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0,4.0,8.0]
def work(args):
    rho,nbw=args
    A=ex.amplitude(rho)
    F,sig,y0=ex.channel_info(THETA_NOM,A,nbw=nbw)
    return rho,nbw,F,sig
if __name__=='__main__':
    t0=time.time()
    jobs=[(r,n) for n in (2.0,4.0) for r in RHOS]
    with mp.Pool(10) as p: res=p.map(work,jobs)
    out={}
    for rho,nbw,F,sig in res: out[(nbw,rho)]=F
    np.save('e1_F.npy',np.array([[out[(n,r)] for r in RHOS] for n in (2.0,4.0)]))
    layouts={'S3':[0,4,8],'S5':[0,4,8,10,6],'S12':list(range(12))}
    print('elapsed %.1fs'%(time.time()-t0))
    for nbw in (2.0,4.0):
        print('--- Bouc-Wen exponent n=%g : CRLB relative std of each parameter (S5 layout, noise 3%%)'%nbw)
        print('rho    '+'  '.join('%9s'%n for n in ex.PNAMES)+'    cond(FIM)')
        for rho in RHOS:
            Fs=out[(nbw,rho)][layouts['S5']].sum(0)
            sd,ev=ex.crlb(Fs)
            print('%5.2f  '%rho+'  '.join('%9.3e'%x for x in sd)+'   %.2e'%(ev.max()/ev.min()))
