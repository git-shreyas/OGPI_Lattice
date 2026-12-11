"""Joint-induced (deviatoric) responses D = Y - Y_lin for both structures, three joint laws and the activation grid.
STRUCT=lattice|tower selects the structure (read at import so spawned workers see it).
Saves the full measured-chain outputs (all channels) so that detectors can be evaluated offline."""
import os, sys
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
STRUCT = os.environ.get('STRUCT', 'tower')
import numpy as np, time, multiprocessing as mp
if STRUCT == 'tower':
    import og_exp_tower as ex
else:
    import og_exp_nn as ex
    ex.ALL = list(range(ex._M['ndof']))
from og_nn import THETA_NOM
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
LAWS = [2.0, 4.0, -1.0]
def work(a):
    law, rho = a; A = ex.amplitude(rho); L = np.array([law])
    Y = ex.model_output(THETA_NOM, A, ex.ALL, nbw=L)
    thl = THETA_NOM.copy(); thl[3] = np.log(1e7)
    Yl = ex.model_output(thl, A, ex.ALL, nbw=L)
    return law, rho, Y, Yl
if __name__ == '__main__':
    t0 = time.time()
    with mp.Pool(10) as p: R = p.map(work, [(l, r) for l in LAWS for r in RHOS])
    Y = np.array([[next(x[2] for x in R if x[0] == l and x[1] == r) for r in RHOS] for l in LAWS])
    Yl = np.array([[next(x[3] for x in R if x[0] == l and x[1] == r) for r in RHOS] for l in LAWS])
    np.savez_compressed('mac2_%s.npz' % STRUCT, Y=Y, Yl=Yl, rhos=RHOS, laws=LAWS)
    print(STRUCT, Y.shape, 'elapsed %.0fs' % (time.time()-t0))
