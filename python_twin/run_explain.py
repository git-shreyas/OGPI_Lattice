"""Data for the explanatory figures (tower, Bouc-Wen m = 2, layout T5, 3% noise).
(1) Sensitivities D, s_F, s_v at every activation level (Lemma 1 made visible).
(2) Residual of the best linear fit at several levels (why the linearity test works).
(3) Noise-free cost landscape in the plane theta* + a_F e_F + a_v v (Corollary 1 made visible)."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import og_exp_tower as ex
from og_nn import THETA_NOM
LAW = np.array([2.0]); S = ex.LAY_T5; KAP = np.exp(THETA_NOM[2])
V = np.array([0, -1/(1+KAP), 1, 0, 0]); EF = np.array([0, 0, 0, 1., 0]); h = 1e-3
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
def y(th, A): return ex.model_output(th, A, S, nbw=LAW)
def sens(rho):
    A = ex.amplitude(rho); thl = THETA_NOM.copy(); thl[3] = np.log(1e7)
    y0 = y(THETA_NOM, A); D = y0-y(thl, A)
    sF = (y(THETA_NOM+h*EF, A)-y(THETA_NOM-h*EF, A))/(2*h); sv = (y(THETA_NOM+h*V, A)-y(THETA_NOM-h*V, A))/(2*h)
    return rho, y0, D, sF, sv
def cost(a):
    rho, aF, av = a; A = ex.amplitude(rho)
    return rho, aF, av, y(THETA_NOM+aF*EF+av*V, A)
if __name__ == '__main__':
    t0 = time.time(); pool = mp.Pool(10)
    R = pool.map(sens, RHOS)
    sig = {r: ex.noise_sigma(ex.model_output(THETA_NOM, ex.amplitude(r), ex.ALL, nbw=LAW))[0] for r in RHOS}
    np.savez_compressed('results_explain/sens_tower.npz', rhos=RHOS, y0=np.array([x[1] for x in R]), D=np.array([x[2] for x in R]),
                        sF=np.array([x[3] for x in R]), sv=np.array([x[4] for x in R]), sig=np.array([sig[r] for r in RHOS]))
    # residuals of the best linear fit (linearity-test fits, seed 0) on the noisy training record
    L = json.load(open('results_regime/lintest_tower.json')); res = {}
    for rho in (0.5, 0.75, 1.0, 1.5):
        A = ex.amplitude(rho); rng = np.random.default_rng(1000); Yc = ex.truth_data(THETA_NOM, A, nbw=LAW); sg = ex.noise_sigma(Yc)
        Yd = (Yc+sg[:, None]*rng.standard_normal(Yc.shape))[S]
        th = np.array([x['theta'] for x in L if x['law'] == 2.0 and x['rho'] == rho and x['seed'] == 0][0])
        Yl = ex.model_output(th, A, S, nbw=LAW); res[str(rho)] = dict(r=(Yd-Yl)[-1].tolist(), dclean=(Yc[S]-Yl)[-1].tolist(), sig=float(sg[0]),
                                                                       c=[x['cost_floor'] for x in L if x['law'] == 2.0 and x['rho'] == rho and x['seed'] == 0][0])
    json.dump(res, open('results_explain/linres_tower.json', 'w'))
    # cost landscape
    G = {0.35: 1.2, 0.75: 0.6, 2.0: 0.06}; n = 21; jobs = []
    for rho, w in G.items():
        g = np.linspace(-w, w, n); jobs += [(rho, aF, av) for aF in g for av in g]
    C = pool.map(cost, jobs); out = {}
    for rho, w in G.items():
        y0 = [x for x in R if x[0] == rho][0][1]; g = np.linspace(-w, w, n)
        Z = np.zeros((n, n))
        for (r, aF, av, yy) in C:
            if r == rho: Z[np.argmin(abs(g-av)), np.argmin(abs(g-aF))] = np.sum((yy-y0)**2)/sig[rho]**2
        out[str(rho)] = dict(g=g.tolist(), chi2=Z.tolist())
    json.dump(out, open('results_explain/landscape_tower.json', 'w')); print('elapsed %.0fs' % (time.time()-t0))
