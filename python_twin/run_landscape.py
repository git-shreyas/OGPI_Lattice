"""Noise-free cost landscape (tower, Bouc-Wen m=2, layout T5) in exact coordinates: alpha_F = change of ln F_y and
t = change of ln kappa with ln s_b adjusted so that the series stiffness sigma_b stays exactly constant. At t = 0 this
curve is tangent to the null direction v of Proposition 1."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import og_exp_tower as ex
from og_nn import THETA_NOM
LAW = np.array([2.0]); S = ex.LAY_T5; K0 = np.exp(THETA_NOM[2])
def theta(aF, t):
    th = THETA_NOM.copy(); th[3] += aF; th[2] += t
    th[1] += -(np.log(K0*np.exp(t))-np.log(1+K0*np.exp(t)))+(np.log(K0)-np.log(1+K0))   # sigma_b fixed exactly
    return th
def job(a):
    rho, aF, t = a; return rho, aF, t, ex.model_output(theta(aF, t), ex.amplitude(rho), S, nbw=LAW)
if __name__ == '__main__':
    t0 = time.time(); G = {0.35: 1.2, 0.75: 0.6, 2.0: 0.06}; n = 25; jobs = []
    for rho, w in G.items():
        g = np.linspace(-w, w, n); jobs += [(rho, aF, t) for aF in g for t in g]
    with mp.Pool(10) as p: C = p.map(job, jobs)
    out = {}
    for rho, w in G.items():
        A = ex.amplitude(rho); y0 = ex.model_output(THETA_NOM, A, S, nbw=LAW); sig = ex.noise_sigma(ex.model_output(THETA_NOM, A, ex.ALL, nbw=LAW))[0]
        g = np.linspace(-w, w, n); Z = np.zeros((n, n))
        for (r, aF, t, yy) in C:
            if r == rho: Z[np.argmin(abs(g-t)), np.argmin(abs(g-aF))] = np.sum((yy-y0)**2)/sig**2
        out[str(rho)] = dict(g=g.tolist(), chi2=Z.tolist())
    json.dump(out, open('results_explain/landscape_tower.json', 'w')); print('elapsed %.0fs' % (time.time()-t0))
