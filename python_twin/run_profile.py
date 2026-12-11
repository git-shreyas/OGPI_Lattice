"""A4: profile likelihood of ln F_y near the identifiability boundary, compared with the Cramer-Rao bound.
Lattice, layout S5, 3% noise, T = 4 s. For each joint law, activation ratio and noise realisation:
  1. maximum-likelihood fit of all five log-parameters (LM, started at the truth);
  2. profile: ln F_y fixed on a grid around the MLE, the other four parameters re-fitted (warm start, walking outwards);
  3. Delta chi2(psi) = 2 (cost(psi) - cost_min); 95% interval where Delta chi2 < 3.841.
The Cramer-Rao bound (marginal, all five unknown) is computed at the truth with the same noise definition.
Run from python_twin/:  python run_profile.py   -> results_review/profile_lnFy.json"""
import os, sys, json, time, numpy as np, multiprocessing as mp
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import og_exp_nn as ex
from og_nn import THETA_NOM
S5 = [0, 4, 8, 10, 6]
LAWS = {'BW n=2': 2.0, 'Dahl i=1': -1.0}
RHOS = [0.2, 0.35, 0.5, 0.75, 1.0]
NSEED = 4
CHI = 3.841
def law_arg(v): return v if v > 0 else np.array([v])

def crb(law, rho):
    A = ex.amplitude(rho); nbw = law_arg(LAWS[law])
    Yc = ex.truth_data(THETA_NOM, A, nbw=nbw); sig = ex.noise_sigma(Yc)
    f = lambda th: (ex.model_output(th, A, S5, nbw=nbw)/sig[S5][:, None])
    J = ex.jac_fd(f, THETA_NOM, range(5)); F = J.T@J
    C = np.linalg.pinv(F)
    return dict(law=law, rho=rho, sd_marg=float(np.sqrt(C[3, 3])), sd_cond=float(1/np.sqrt(F[3, 3])))

def task(args):
    law, rho, seed = args; t0 = time.time()
    rng = np.random.default_rng(7000+seed+100*RHOS.index(rho)+1000*list(LAWS).index(law))
    nbw = law_arg(LAWS[law]); A = ex.amplitude(rho)
    Yc = ex.truth_data(THETA_NOM, A, nbw=nbw); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    def resid(th): return ((ex.model_output(th, A, S5, nbw=nbw)-Yd)/sig[S5][:, None]).ravel()
    th_hat, c_hat, _, _ = ex.lm_fit(resid, THETA_NOM.copy(), [0, 1, 2, 3, 4], maxit=60)
    # re-polish from the best point found
    th_hat, c_hat, _, _ = ex.lm_fit(resid, th_hat, [0, 1, 2, 3, 4], maxit=30)
    prof = [dict(psi=float(th_hat[3]), cost=float(c_hat), theta=th_hat.tolist())]
    up = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for sgn in (+1, -1):
        th = th_hat.copy()
        for d in up:
            psi = th_hat[3]+sgn*d
            if psi > ex.HI[3]-0.01 or psi < ex.LO[3]+0.01: break
            th = th.copy(); th[3] = psi
            th, c, _, _ = ex.lm_fit(resid, th, [0, 1, 2, 4], maxit=40)
            dchi = 2*(c-c_hat)
            prof.append(dict(psi=float(psi), cost=float(c), theta=th.tolist()))
            if dchi > 4*CHI and d >= 0.05: break
    # Delta chi2 against the lowest cost found anywhere on the profile (guards against an imperfect MLE)
    cmin = min(p['cost'] for p in prof)
    for p in prof: p['dchi2'] = 2*(p['cost']-cmin)
    prof.sort(key=lambda p: p['psi'])
    return dict(law=law, rho=rho, seed=seed, cost_min=float(cmin), cost_mle=float(c_hat), theta_hat=th_hat.tolist(),
                lnFy_hat_err=float(th_hat[3]-THETA_NOM[3]), profile=prof, secs=time.time()-t0)

if __name__ == '__main__':
    t0 = time.time()
    jobs = [(l, r, s) for l in LAWS for r in RHOS for s in range(NSEED)]
    with mp.Pool(10) as p:
        C = p.starmap(crb, [(l, r) for l in LAWS for r in RHOS])
        R = []
        for res in p.imap_unordered(task, jobs):
            R.append(res); print('%s rho=%g seed=%d lnFy_hat_err=%+.4f  npts=%d  %.0fs' % (res['law'], res['rho'], res['seed'], res['lnFy_hat_err'], len(res['profile']), res['secs']), flush=True)
    os.makedirs('results_review', exist_ok=True)
    json.dump(dict(crb=C, runs=R, noise=0.03, layout='S5', T=4.0), open('results_review/profile_lnFy.json', 'w'))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
