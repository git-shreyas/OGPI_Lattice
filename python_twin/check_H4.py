"""Check of assumption (H4): ||P_perp D|| / ||D|| bounded away from zero as rho -> 0 (baseline layouts)."""
import os, sys, json
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
STRUCT = os.environ.get('STRUCT', 'tower')
import numpy as np, multiprocessing as mp
if STRUCT == 'tower':
    import og_exp_tower as ex; LAY = ex.LAY_T5; nd = ex.M['ndof']
else:
    import og_exp_nn as ex; LAY = [0, 4, 8, 10, 6]; nd = ex._M['ndof']
from og_nn import THETA_NOM
def job(a):
    law, rho = a; L = np.array([law]); A = ex.amplitude(rho); out = list(range(nd))
    f = lambda th: ex.model_output(th, A, out, nbw=L)
    thl = THETA_NOM.copy(); thl[3] = np.log(1e7); D = (f(THETA_NOM)-f(thl))[LAY].ravel()
    J = ex.jac_fd(f, thl, [0, 1, 4]); nt = D.size//len(LAY); Js = np.concatenate([J[i*nt:(i+1)*nt] for i in LAY], axis=0)
    Q, _ = np.linalg.qr(Js); dp = D-Q@(Q.T@D)
    return law, rho, float(np.linalg.norm(dp)/np.linalg.norm(D))
if __name__ == '__main__':
    R = mp.Pool(10).map(job, [(l, r) for l in (2.0, 4.0, -1.0) for r in (0.1, 0.2, 0.35, 0.5, 0.75)])
    json.dump(R, open('results_theory/H4_%s.json' % STRUCT, 'w'))
    for l in (2.0, 4.0, -1.0): print(STRUCT, l, ' '.join('%.3f' % x[2] for x in R if x[0] == l))
