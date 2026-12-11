"""A4, second pass: repair the profiles of run_profile.py, whose inner fits (four nuisance parameters, LM with forward
differences, warm start in one direction) stopped at local minima in the stick regime (non-monotone profiles; lower costs
found away from the first MLE).
For each run of results_review/profile_lnFy.json:
  grid = the psi values of the first pass plus the true ln F_y;
  repeat up to MAXPASS = 3 sweeps (upwards, then downwards): at each psi refit the nuisance parameters from the neighbour just
  visited (and, in the first sweep, from the stored point) by LM (maxit 60, tol 1e-8), keep the lowest cost; points more than
  20 in Delta chi2 above the minimum (and whose neighbour is too) are skipped;
  stop when no cost improves by more than 0.02 in a full up-and-down pass;
  finally refit all five parameters from the lowest profile point (polished MLE) and add it to the profile.
Delta chi2 = 2 (cost - min cost on the profile); the truth is covered by the 95% profile interval if Delta chi2(truth) < 3.841.
Run from python_twin/:  python run_profile2.py  -> results_review/profile_lnFy_v2.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM
from run_profile import S5, LAWS, RHOS, law_arg
MAXPASS = 3; SKIP = 20.0

def fit_n(resid, th0):
    th, c, _, _ = ex.lm_fit(resid, th0, [0, 1, 2, 4], maxit=60, tol=1e-8)
    return th, c

def task(r):
    t0 = time.time(); law, rho, seed = r['law'], r['rho'], r['seed']
    rng = np.random.default_rng(7000+seed+100*RHOS.index(rho)+1000*list(LAWS).index(law))   # same data as the first pass
    nbw = law_arg(LAWS[law]); A = ex.amplitude(rho)
    Yc = ex.truth_data(THETA_NOM, A, nbw=nbw); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    def resid(th): return ((ex.model_output(th, A, S5, nbw=nbw)-Yd)/sig[S5][:, None]).ravel()
    pts = {round(p['psi'], 10): dict(psi=p['psi'], cost=p['cost'], theta=np.array(p['theta'])) for p in r['profile']}
    pt = THETA_NOM[3]
    if round(pt, 10) not in pts:
        near = min(pts.values(), key=lambda p: abs(p['psi']-pt)); th = near['theta'].copy(); th[3] = pt
        th, c = fit_n(resid, th); pts[round(pt, 10)] = dict(psi=pt, cost=c, theta=th)
    keys = sorted(pts); npass = 0; nfit = 0
    for npass in range(1, MAXPASS+1):
        best_impr = 0.0
        for order in (keys, keys[::-1]):
            cmin = min(p['cost'] for p in pts.values()); prev = None
            for k in order:
                p = pts[k]
                if 2*(p['cost']-cmin) > SKIP and (prev is None or 2*(prev['cost']-cmin) > SKIP): prev = p; continue
                cands = ([p['theta']] if npass == 1 else []) + ([prev['theta']] if prev is not None else [])
                for th0 in cands:
                    th0 = th0.copy(); th0[3] = p['psi']; th, c = fit_n(resid, th0); nfit += 1
                    if c < p['cost']-1e-9: best_impr = max(best_impr, p['cost']-c); p['cost'] = c; p['theta'] = th
                prev = p
        print('   %s rho=%g seed=%d pass %d: largest cost improvement %.3f, %.0f s' % (law, rho, seed, npass, best_impr, time.time()-t0), flush=True)
        if best_impr < 0.02: break
    # polished MLE from the lowest profile point
    kb = min(pts, key=lambda k: pts[k]['cost'])
    th, c, _, _ = ex.lm_fit(resid, pts[kb]['theta'].copy(), [0, 1, 2, 3, 4], maxit=80, tol=1e-9)
    if c < pts[kb]['cost']-1e-9 and round(th[3], 10) not in pts: pts[round(th[3], 10)] = dict(psi=float(th[3]), cost=c, theta=th)
    cmin = min(p['cost'] for p in pts.values())
    prof = [dict(psi=float(p['psi']), cost=float(p['cost']), dchi2=float(2*(p['cost']-cmin)), theta=p['theta'].tolist()) for p in pts.values()]
    prof.sort(key=lambda q: q['psi'])
    kmin = min(prof, key=lambda q: q['cost'])
    dtruth = [q['dchi2'] for q in prof if abs(q['psi']-pt) < 1e-9][0]
    mono = all((prof[i+1]['dchi2']-prof[i]['dchi2'])*(1 if prof[i]['psi'] >= kmin['psi'] else -1) >= -0.2 for i in range(len(prof)-1))
    return dict(law=law, rho=rho, seed=seed, cost_min=float(cmin), lnFy_hat_err=float(kmin['psi']-pt), dchi2_truth=float(dtruth),
                monotone=bool(mono), passes=npass, fits=nfit, first_pass_cost_min=r['cost_min'], profile=prof, secs=time.time()-t0)

if __name__ == '__main__':
    t0 = time.time(); D = json.load(open('results_review/profile_lnFy.json'))
    runs = sorted(D['runs'], key=lambda r: r['rho'])          # slowest (low rho) first
    out = []
    with mp.Pool(10) as pool:
        for res in pool.imap_unordered(task, runs):
            out.append(res)
            print('%s rho=%g seed=%d  MLE err %+.4f  dchi2(truth) %.2f  monotone %s  passes %d  cost_min %.3f (first pass %.3f)  %.0fs'
                  % (res['law'], res['rho'], res['seed'], res['lnFy_hat_err'], res['dchi2_truth'], res['monotone'], res['passes'],
                     res['cost_min'], res['first_pass_cost_min'], res['secs']), flush=True)
    json.dump(dict(crb=D['crb'], runs=out, noise=0.03, layout='S5', T=4.0), open('results_review/profile_lnFy_v2.json', 'w'))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
