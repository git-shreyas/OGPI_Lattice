"""Case B re-run with multi-start for the free boundary-spring stiffness (starts 1e4, 1e5, 1e6, 1e7 N/m; best kept)."""
import sys, json, time, multiprocessing as mp, numpy as np
import lintest_robust_lib as L
import og_exp_nn as ex
from og_nn import THETA_NOM
def jobB(a):
    law, rho, seed, kbd, k0 = a; Lw = np.array([law]); A = ex.amplitude(rho); rng = np.random.default_rng(1000+seed)
    bnd = [(L.BDOF[0], kbd), (L.BDOF[1], kbd)]
    Yc = ex.truth_data(THETA_NOM, A, nbw=Lw, boundary=bnd); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[L.LAY]; s_use = sig[0]
    th0 = THETA_NOM.copy(); th0[3] = np.log(1e7)
    def model(x):
        th = th0.copy(); th[[0, 1, 4]] = x[:3]
        return ex.model_output(th, A, L.LAY, nbw=Lw, boundary=[(L.BDOF[0], np.exp(x[3])), (L.BDOF[1], np.exp(x[3]))])
    res = lambda x: ((model(x)-Yd)/s_use).ravel()
    x0 = np.r_[th0[[0, 1, 4]], np.log(k0)]; lo = np.r_[ex.LO[[0, 1, 4]], np.log(1.0)]; hi = np.r_[ex.HI[[0, 1, 4]], np.log(1e9)]
    x, c = L.lm(res, x0, lo, hi, maxit=40)
    return dict(case='B', law=law, rho=rho, seed=seed, kbd=kbd, k0=k0, cost_floor=float(c/(0.5*Yd.size)), x=x.tolist())
if __name__ == '__main__':
    jobs = [(2.0, r, 0, k, k0) for k in (1e6, 3e6) for r in (0.1, 0.35, 0.5, 0.75, 1.0, 1.5) for k0 in (1e5, 1e6, 1e7)]
    out = []; t0 = time.time()
    with mp.Pool(int(sys.argv[1])) as p:
        for res in p.imap_unordered(jobB, jobs):
            out.append(res); json.dump(out, open('results_regime/lintest_robust_B_multistart.json', 'w'))
            print(len(out), 'B', res['rho'], '%.0e' % res['kbd'], 'k0 %.0e' % res['k0'], '%.3f' % res['cost_floor'], 'k_fit %.2e' % np.exp(res['x'][3]), '%.0fs' % (time.time()-t0), flush=True)
