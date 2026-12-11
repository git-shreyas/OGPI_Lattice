"""Tower study T4: joint-to-joint scatter of the slip load (bolt preload variability).
Truth: per-joint slip loads F_y,e = F_y * f_e, ln f_e ~ N(0, s^2), s = sqrt(ln(1+COV^2)); Bouc-Wen n = 2.
Model: common slip load (the paper's model), true law, only ln F_y free. Layout T5, 3% noise."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, sys, multiprocessing as mp
import og_exp_tower as ex
import og_het as H
from og_nn import THETA_NOM, measure
M = ex.M; LAW = np.array([2.0]); S = ex.LAY_T5; OFF_H = 0.37
def out(theta, A, outidx, dt, fyfac=None, off=0.0):
    Y, _, _, _, _ = H.simulate(M, theta, dt, ex.CFG['T'], A, outidx, nbw=LAW, off=off, fyfac=fyfac)
    return measure(Y, int(round(1.0/ex.CFG['fs']/dt)), ex.CFG['fs']), H.simulate.last['Npk']
def th(lnfy): t = THETA_NOM.copy(); t[3] = lnfy; return t
def job(args):
    cov, real, rho = args
    rng = np.random.default_rng(500+real); s = np.sqrt(np.log(1+cov**2))
    f = np.ones(M['nb']); f[M['isj'] == 1] = np.exp(s*rng.standard_normal(int(M['isj'].sum())))
    A = ex.amplitude(rho)
    Yc, Npk = out(THETA_NOM, A, ex.ALL, ex.CFG['dt_true'], f); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*np.random.default_rng(1000+real).standard_normal(Yc.shape))[S]; sg = sig[S][:, None]
    res = lambda p: ((out(th(p), A, S, ex.CFG['dt_fit'])[0]-Yd)/sg).ravel()
    p = THETA_NOM[3]+0.25; r = res(p); c = 0.5*r@r; lam = 1e-2
    for it in range(25):
        h = 1e-3; J = (res(p+h)-r)/h; g = J@r; Hh = J@J; ok = False
        for _ in range(8):
            pn = p-g/(Hh*(1+lam)); rn = res(pn); cn = 0.5*rn@rn
            if cn < c: dc = c-cn; p, r, c = pn, rn, cn; lam /= 3; ok = True; break
            lam *= 4
        if not ok or dc < 1e-7*c: break
    j = M['isj'] == 1; lnf = np.log(f[j]); act = (Npk[j]/(np.exp(THETA_NOM[3])*f[j]))
    Yh, _ = out(THETA_NOM, ex.amplitude(rho, OFF_H), ex.ALL, ex.CFG['dt_true'], f, off=OFF_H)
    Yp, _ = out(th(p), ex.amplitude(rho, OFF_H), ex.ALL, ex.CFG['dt_fit'], off=OFF_H)
    Yc2, _ = out(THETA_NOM, ex.amplitude(rho, OFF_H), ex.ALL, ex.CFG['dt_fit'], off=OFF_H)
    return dict(cov=cov, real=real, rho=rho, lnFy_err=float(p-THETA_NOM[3]), mean_lnf=float(lnf.mean()),
                mean_lnf_active=float(lnf[act >= 0.8].mean()) if (act >= 0.8).any() else None, n_active=int((act >= 0.8).sum()),
                wmean_lnf=float((lnf*act).sum()/act.sum()), cost_floor=float(c/(0.5*Yd.size)),
                heldout=float(np.linalg.norm(Yp-Yh)/np.linalg.norm(Yh)), heldout_nominal=float(np.linalg.norm(Yc2-Yh)/np.linalg.norm(Yh)))
if __name__ == '__main__':
    t0 = time.time(); jobs = [(c, r, rho) for c in (0.1, 0.2, 0.3) for r in range(5) for rho in (0.75, 2.0, 5.0)]
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p: R = p.map(job, jobs)
    json.dump(R, open('tower_het.json', 'w'))
    for c in (0.1, 0.2, 0.3):
        for rho in (0.75, 2.0, 5.0):
            x = [q for q in R if q['cov'] == c and q['rho'] == rho]
            e = np.array([q['lnFy_err'] for q in x]); mA = np.array([q['mean_lnf_active'] or np.nan for q in x]); m0 = np.array([q['mean_lnf'] for q in x])
            print('COV %.1f rho %.2f: lnFy err %s | mean ln f (all) %s | (active) %s | cost/floor %s | held-out %s (nominal-Fy model %s)' % (
                c, rho, np.round(e, 3), np.round(m0, 3), np.round(mA, 3), np.round([q['cost_floor'] for q in x], 2),
                np.round([q['heldout'] for q in x], 4), np.round([q['heldout_nominal'] for q in x], 4)))
    print('elapsed %.0fs' % (time.time()-t0))
