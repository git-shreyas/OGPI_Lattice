"""Tower: Fisher information on ln F_y versus activation ratio and record length (Bouc-Wen n=2, layout T5, 3% noise)."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import og_exp_tower as ex
import og_exp_nn as _b
from og_nn import THETA_NOM
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; TS = [4.0, 16.0, 32.0]
def job(a):
    T, rho = a
    if ex.CFG['T'] != T: ex.CFG['T'] = T; _b._AMP_CACHE.clear()
    A = ex.amplitude(rho); F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=np.array([2.0]))
    Fs = F[ex.LAY_T5].sum(0)
    return T, rho, np.sqrt(np.diag(np.linalg.inv(Fs))).tolist(), float(1/np.sqrt(Fs[3, 3]))
if __name__ == '__main__':
    t0 = time.time()
    with mp.Pool(10) as p: R = p.map(job, [(T, r) for T in TS for r in RHOS])
    J = json.load(open('tower_ident.json'))
    out = {'rhos': RHOS, 'T': [4.0, 8.0, 16.0, 32.0], 'sd': {}, 'sdc': {}}
    for T in TS:
        out['sd'][str(T)] = [next(x[2] for x in R if x[0] == T and x[1] == r) for r in RHOS]
        out['sdc'][str(T)] = [next(x[3] for x in R if x[0] == T and x[1] == r) for r in RHOS]
    out['sd']['8.0'] = J['BW n=2']['sd']; out['sdc']['8.0'] = J['BW n=2']['sdc']
    json.dump(out, open('tower_T.json', 'w'))
    for T in out['T']:
        print('T=%4.0f s  sd(lnFy):' % T, ' '.join('%.1e' % s[3] for s in out['sd'][str(T)]))
    print('elapsed %.0fs' % (time.time()-t0))
