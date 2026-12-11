# Run from a copy of python_twin with EPS_S = 1e-6 set in og_core.py and og_nn.py (numba caches the constant).
"""Round-2 review: conditional sd(ln F_y | others) on a dense stick-window grid, exact sign (EPS_S=1e-6 in this copy).
Usage: STRUCT=lattice|tower python dense_fisher.py"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
STRUCT = os.environ.get('STRUCT', 'lattice')
import numpy as np, json, time, multiprocessing as mp
import og_core
if STRUCT == 'tower':
    import og_exp_tower as ex; LAY = ex.LAY_T5
else:
    import og_exp_nn as ex; LAY = [0, 4, 8, 10, 6]
from og_nn import THETA_NOM
RHOS = [0.05, 0.075, 0.1, 0.14, 0.2, 0.25, 0.3, 0.35, 0.5, 0.75]; LAWS = [2.0, 4.0, -1.0]; MM = {2.0: 2, 4.0: 4, -1.0: 1}
def job(a):
    law, rho = a; A = ex.amplitude(rho)
    F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=np.array([law]))
    FS = F[LAY].sum(0)
    return dict(law=law, m=MM[law], rho=rho, sd_c=float(FS[3, 3]**-0.5), eps=float(og_core.EPS_S))
if __name__ == '__main__':
    t0 = time.time()
    with mp.Pool(4) as p: R = p.map(job, [(l, r) for l in LAWS for r in RHOS])
    json.dump(R, open('results_theory/dense_%s_eps%g.json' % (STRUCT, og_core.EPS_S), 'w'))
    for l in LAWS:
        x = [q for q in R if q['law'] == l]
        print(STRUCT, 'm=%d' % MM[l], ' '.join('%.3g' % q['sd_c'] for q in x))
    print('%.1f min' % ((time.time()-t0)/60))
