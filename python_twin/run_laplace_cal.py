"""Round-4 review: calibration of the Laplace (Gauss-Newton) uncertainty of the learned closure over repeated noise, and
stationarity at LM termination.
Lattice, layout S5, 3% relative noise, T = 4 s, closure fits exactly as in run_o4.py (start ln F_y offset by a random sign
times U(0.15, 0.35), weights N(0, 0.1), LM with ridge 1e-2, at most 40 iterations). For rho = 2 and 5, NREAL noise
realisations each, with the data generated at the identification time step ('same') or at half of it ('half', as in the paper).
Per fit: Laplace covariance as run_laplace_closure.py (central differences, h = 1e-3, ridge rows included); gradient
g = J^T r of the cost (data and ridge rows) at termination and the Newton decrement sqrt(g^T H^-1 g), the distance to the
local Gauss-Newton optimum in posterior standard deviations; coverage of ln F_y by +-1.96 sd; pointwise 95% band of
h_w(z, s) on 99 z points for s = +-1, compared with the true Bouc-Wen law; coverage per grid point across realisations inside
the visited z-range of the most loaded joint (run_laplace_closure.visited_z).
Run from python_twin/:  python run_laplace_cal.py  -> results_review/laplace_cal.json (+ .log)"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM
from run_o4 import lm, sim, S5, NW
from run_laplace_closure import hcurve, htrue, visited_z, ZG
RIDGE = 1e-2; NREAL = int(sys.argv[1]) if len(sys.argv) > 1 else 25; RHOS = (2.0, 5.0)

def band(w, S):
    out = {}
    for s in (+1, -1):
        hw = hcurve(w, s); g = []
        for k in range(NW):
            dw = np.zeros(NW); dw[k] = 1e-5; g.append((hcurve(w+dw, s)-hcurve(w-dw, s))/2e-5)
        g = np.array(g); sd = np.sqrt(np.einsum('kz,kl,lz->z', g, S[1:, 1:], g))
        out[str(s)] = dict(h=hw.tolist(), sd=sd.tolist())
    return out

if __name__ == '__main__':
    t0 = time.time(); pool = mp.Pool(10); R = []; VIS = {}; HT = {str(s): htrue(s).tolist() for s in (+1, -1)}
    for rho in RHOS:
        VIS[str(rho)] = visited_z(rho); A = ex.amplitude(rho)
        for mode in ('same', 'half'):
            Yc = ex.model_output(THETA_NOM, A, np.arange(ex._M['ndof'])) if mode == 'same' else ex.truth_data(THETA_NOM, A)
            sig = ex.noise_sigma(Yc); sg = sig[S5][:, None]
            for seed in range(NREAL):
                t1 = time.time(); rng = np.random.default_rng(31000+seed+(0 if mode == 'same' else 5000)+int(100*rho))
                Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
                dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35); w0 = rng.normal(0, 0.1, NW)
                p, cost, nsim, it, hist = lm('nn', np.r_[THETA_NOM[3]+dFy, w0], A, Yd, sig, pool)
                n = len(p); h = 1e-3
                tasks = [('nn', p+h*np.eye(n)[k], A, S5, 0.0) for k in range(n)]+[('nn', p-h*np.eye(n)[k], A, S5, 0.0) for k in range(n)]
                Ys = pool.map(sim, tasks)
                Jd = np.array([((Ys[k]-Ys[n+k])/(2*h)/sg).ravel() for k in range(n)]).T
                rd = ((sim(('nn', p, A, S5, 0.0))-Yd)/sg).ravel()
                H = Jd.T@Jd; H[1:, 1:] += RIDGE*np.eye(NW)
                g = Jd.T@rd; g[1:] += RIDGE*p[1:]
                S = np.linalg.inv(H); dec = float(np.sqrt(max(g@S@g, 0.0)))
                sd = float(np.sqrt(S[0, 0])); err = float(p[0]-THETA_NOM[3])
                rec = dict(rho=rho, mode=mode, seed=seed, lnFy_err=err, sd_lnFy=sd, z_score=err/sd, cover=bool(abs(err) < 1.96*sd),
                           cost_floor_ratio=float(cost/(0.5*Yd.size)), it=it, grad_norm=float(np.linalg.norm(g)), grad_lnFy=float(g[0]),
                           newton_dec=dec, band=band(np.array(p[1:]), S), w=p[1:].tolist(), secs=time.time()-t1)
                R.append(rec)
                print('rho=%g %s seed=%2d  lnFy err %+.2e  sd %.2e  z %+.2f  cost/floor %.3f  it %d  |g| %.2e  Newton dec %.2e  (%.0fs)' % (
                    rho, mode, seed, err, sd, err/sd, rec['cost_floor_ratio'], it, rec['grad_norm'], dec, rec['secs']), flush=True)
                json.dump(dict(z=ZG.tolist(), htrue=HT, visited=VIS, runs=R), open('results_review/laplace_cal.json', 'w'))
    # summary
    S = []
    for rho in RHOS:
        for mode in ('same', 'half'):
            for conv in (False, True):
                x = [r for r in R if r['rho'] == rho and r['mode'] == mode and (not conv or r['cost_floor_ratio'] <= 1.5)]
                if not x: continue
                zs = np.array([r['z_score'] for r in x]); rec = dict(rho=rho, mode=mode, converged_only=conv, n=len(x),
                    cover=int(sum(r['cover'] for r in x)), sd_z=float(np.std(zs, ddof=1)), mean_z=float(zs.mean()),
                    sd_err=float(np.std([r['lnFy_err'] for r in x], ddof=1)), median_sd=float(np.median([r['sd_lnFy'] for r in x])),
                    max_newton_dec=float(max(r['newton_dec'] for r in x)), median_newton_dec=float(np.median([r['newton_dec'] for r in x])))
                for s in ('1', '-1'):
                    lo, hi = VIS[str(rho)]['lo'][int(s)], VIS[str(rho)]['hi'][int(s)]; ins = (ZG >= lo) & (ZG <= hi)
                    cov = np.array([np.abs(np.array(r['band'][s]['h'])-np.array(HT[s])) <= 1.96*np.array(r['band'][s]['sd']) for r in x])
                    rec['band_cover_in_'+s] = float(cov[:, ins].mean()); rec['band_cover_in_min_'+s] = float(cov[:, ins].mean(0).min())
                    rec['band_cover_out_'+s] = float(cov[:, ~ins].mean()) if (~ins).any() else None
                S.append(rec)
                print('SUMMARY rho=%g %s %s n=%d  ln F_y covered %d/%d  sd(z) %.2f  mean z %+.2f  sd(err) %.2e vs median Laplace sd %.2e  Newton dec median %.2e max %.2e | band inside: load %.2f (min %.2f) unload %.2f (min %.2f)' % (
                    rho, mode, 'conv' if conv else 'all ', rec['n'], rec['cover'], rec['n'], rec['sd_z'], rec['mean_z'], rec['sd_err'], rec['median_sd'],
                    rec['median_newton_dec'], rec['max_newton_dec'], rec['band_cover_in_1'], rec['band_cover_in_min_1'], rec['band_cover_in_-1'], rec['band_cover_in_min_-1']), flush=True)
    json.dump(dict(z=ZG.tolist(), htrue=HT, visited=VIS, runs=R, summary=S, ridge=RIDGE, nreal=NREAL), open('results_review/laplace_cal.json', 'w'))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
