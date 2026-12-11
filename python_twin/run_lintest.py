"""Linearity-test regime detector. At each activation level, fit the best LINEAR model (joints locked: F_y -> inf;
free s_c, s_b, xi; kappa at its design value) to the noisy measured channels of the baseline layout. The level at
which the linear fit can no longer reach the noise floor (cost > 1.5 x floor) marks the onset of joint-induced
nonlinearity. STRUCT=lattice|tower."""
import os, sys
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
STRUCT = os.environ.get('STRUCT', 'tower')
import numpy as np, json, time, multiprocessing as mp
if STRUCT == 'tower':
    import og_exp_tower as ex; LAY = ex.LAY_T5
else:
    import og_exp_nn as ex; LAY = [0, 4, 8, 10, 6]
from og_nn import THETA_NOM
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; LAWS = [2.0, 4.0, -1.0]
NOISE = float(os.environ.get('NOISE', '0.03'))
def job(a):
    law, rho, seed = a; L = np.array([law]); A = ex.amplitude(rho)
    rng = np.random.default_rng(1000+seed)
    Yc = ex.truth_data(THETA_NOM, A, nbw=L); sig = ex.noise_sigma(Yc, NOISE)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[LAY]; sg = sig[LAY][:, None]
    th0 = THETA_NOM.copy(); th0[3] = np.log(1e7)
    res = lambda th: ((ex.model_output(th, A, LAY, nbw=L)-Yd)/sg).ravel()
    th, cost, nsim, it = ex.lm_fit(res, th0, [0, 1, 4], maxit=30)
    return dict(law=law, rho=rho, seed=seed, cost_floor=float(cost/(0.5*Yd.size)), theta=th.tolist(), it=it)
if __name__ == '__main__':
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5); t0 = time.time()
    with mp.Pool(10) as p: R = p.map(job, [(l, r, s) for l in LAWS for r in RHOS for s in seeds])
    tag = os.environ.get('TAG', '')
    json.dump(R, open('lintest_%s%s.json' % (STRUCT, tag), 'w'))
    for l in LAWS:
        print(STRUCT, 'law', l, ' '.join('%.2f' % np.median([x['cost_floor'] for x in R if x['law'] == l and x['rho'] == r]) for r in RHOS))
    print('elapsed %.0fs' % (time.time()-t0))
