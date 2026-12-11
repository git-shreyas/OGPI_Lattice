"""A4, focused version: profile likelihood of ln F_y at the identifiability boundary, against the Cramer-Rao (Wald) interval.
Why focused: in the stick regime (Bouc-Wen rho <= 0.5, Dahl rho <= 0.35) the first-pass profiles of run_profile.py were not
monotone because the nuisance fits stall in the stick null space (condition numbers 1e8-1e11), and a repair with repeated
sweeps (run_profile2.py) needed more than 10 h per case and was abandoned. Those profiles are reported as not computable.
Cases here: the boundary cases whose first-pass profiles were monotone: Bouc-Wen n=2 at rho = 0.75, 1; Dahl i=1 at rho = 0.5,
0.75, 1; four noise realisations each (same data as run_profile.py).
For each case: grid = first-pass points + truth + psi_min + sd_W x {-3, -2.5, ..., 3} (sd_W = marginal CRB sd);
two sweeps (up, down) from the lowest point, each point refitted (LM as in the first pass, maxit 40) from its neighbour and
from the nearest stored point, lowest cost kept; Delta chi2 = 2 (cost - min); 95% interval at 3.841 (linear interpolation);
truth covered if Delta chi2(truth) < 3.841.
Run from python_twin/:  python run_profile3.py  -> results_review/profile_lnFy_v3.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM
from run_profile import S5, LAWS, RHOS, law_arg
CASES = {('BW n=2', 0.75), ('BW n=2', 1.0), ('Dahl i=1', 0.5), ('Dahl i=1', 0.75), ('Dahl i=1', 1.0)}

def task(args):
    r, sdw = args; t0 = time.time(); law, rho, seed = r['law'], r['rho'], r['seed']
    rng = np.random.default_rng(7000+seed+100*RHOS.index(rho)+1000*list(LAWS).index(law))
    nbw = law_arg(LAWS[law]); A = ex.amplitude(rho)
    Yc = ex.truth_data(THETA_NOM, A, nbw=nbw); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    def resid(th): return ((ex.model_output(th, A, S5, nbw=nbw)-Yd)/sig[S5][:, None]).ravel()
    def fit(th0, psi):
        th0 = th0.copy(); th0[3] = psi
        th, c, _, _ = ex.lm_fit(resid, th0, [0, 1, 2, 4], maxit=40); return th, c
    stored = [dict(psi=p['psi'], cost=p['cost'], theta=np.array(p['theta'])) for p in r['profile']]
    pmin = min(stored, key=lambda p: p['cost'])['psi']; pt = THETA_NOM[3]
    grid = sorted(set([round(p['psi'], 10) for p in stored] + [round(pt, 10)] + [round(pmin+k*sdw, 10) for k in np.arange(-3, 3.01, 0.5)]))
    pts = {}
    for g in grid:
        near = min(stored, key=lambda p: abs(p['psi']-g))
        if abs(near['psi']-g) < 1e-9: pts[g] = dict(psi=g, cost=near['cost'], theta=near['theta'].copy())
        else: pts[g] = dict(psi=g, cost=np.inf, theta=near['theta'].copy())
    keys = sorted(pts); nfit = 0
    for sweep in range(2):
        kmin = min(keys, key=lambda k: pts[k]['cost'] if np.isfinite(pts[k]['cost']) else 1e300)
        i0 = keys.index(kmin)
        for order in (keys[i0:], keys[:i0+1][::-1]):
            prev = None
            for k in order:
                p = pts[k]; near = min(stored, key=lambda q: abs(q['psi']-k))
                for th0 in [near['theta']] + ([prev['theta']] if prev is not None else []):
                    th, c = fit(th0, p['psi']); nfit += 1
                    if c < p['cost']-1e-9: p['cost'] = c; p['theta'] = th
                prev = p
    # polished MLE
    kb = min(pts, key=lambda k: pts[k]['cost'])
    th, c, _, _ = ex.lm_fit(resid, pts[kb]['theta'].copy(), [0, 1, 2, 3, 4], maxit=40)
    if c < pts[kb]['cost']-1e-9: pts[round(float(th[3]), 10)] = dict(psi=float(th[3]), cost=c, theta=th)
    cmin = min(p['cost'] for p in pts.values())
    prof = sorted([dict(psi=float(p['psi']), cost=float(p['cost']), dchi2=float(2*(p['cost']-cmin)), theta=np.asarray(p['theta']).tolist())
                   for p in pts.values()], key=lambda q: q['psi'])
    km = min(prof, key=lambda q: q['cost'])
    dtruth = [q['dchi2'] for q in prof if abs(q['psi']-pt) < 1e-9][0]
    mono = all((prof[i+1]['dchi2']-prof[i]['dchi2'])*(1 if prof[i]['psi'] >= km['psi'] else -1) >= -0.2 for i in range(len(prof)-1))
    return dict(law=law, rho=rho, seed=seed, cost_min=float(cmin), lnFy_hat_err=float(km['psi']-pt), dchi2_truth=float(dtruth),
                monotone=bool(mono), fits=nfit, sd_wald=sdw, profile=prof, secs=time.time()-t0)

if __name__ == '__main__':
    t0 = time.time(); D = json.load(open('results_review/profile_lnFy.json'))
    CRB = {(c['law'], c['rho']): c['sd_marg'] for c in D['crb']}
    jobs = [(r, CRB[(r['law'], r['rho'])]) for r in D['runs'] if (r['law'], r['rho']) in CASES]
    out = []
    with mp.Pool(10) as pool:
        for res in pool.imap_unordered(task, jobs):
            out.append(res)
            print('%s rho=%g seed=%d  MLE err %+.4f  dchi2(truth) %.2f  monotone %s  fits %d  %.0fs'
                  % (res['law'], res['rho'], res['seed'], res['lnFy_hat_err'], res['dchi2_truth'], res['monotone'], res['fits'], res['secs']), flush=True)
    json.dump(dict(crb=D['crb'], runs=out, noise=0.03, layout='S5', T=4.0, cases=sorted([list(c) for c in CASES])),
              open('results_review/profile_lnFy_v3.json', 'w'))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
