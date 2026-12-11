"""Review revision (M4, M5): closure experiments with a harder truth.
 STUDY=pinch   : truth = PINCHED Bouc-Wen (h(0)=1-zeta, outside the closure's family); methods oracle (pinched law, F_y free),
                 bw (Bouc-Wen n=2, misspecified), nn (closure).
 STUDY=perturb : truth = Bouc-Wen n=2 on a lattice whose 14 member stiffnesses are perturbed randomly (COV 3%, unmodelled);
                 methods oracle, dahl, nn.
 STUDY=jointlin: truth = Bouc-Wen n=2 (standard); method nn_lin = closure + ln F_y + (ln s_c, ln s_b, ln xi) all free.
STUDY=perturblin: truth as in perturb; methods oracle_lin (Bouc-Wen n=2 known, ln F_y + ln s_c, ln s_b, ln xi free) and nn_lin.
STAGED variants (study jointlin_st / perturblin_st): nn_lin fitted in two stages, first closure + ln F_y with the linear
 parameters held at their start values, then all parameters free.
usage: python run_o4_staged.py jointlin_st|perturblin_st RHOS SEEDS NPROC"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, sys, multiprocessing as mp
import og_exp_nn as ex
from og_nn import *
S5 = [0, 4, 8, 10, 6]; ALL = list(range(12)); UNM = [i for i in ALL if i not in S5]; OFF_H = 0.37; NW = 25
PINCH = np.array([102.0, 0.6, 0.2])
STUDY = sys.argv[1].replace('_st', ''); STUDY_TAG = sys.argv[1]
_MP = dict(ex._M); _MP['kb0'] = ex._M['kb0']*np.exp(0.03*np.random.default_rng(777).standard_normal(len(ex._M['kb0'])))
def truth(A, outidx=None, off=0.0):
    if STUDY == 'pinch': return ex.truth_data(THETA_NOM, A, off=off, nbw=PINCH)
    if STUDY in ('perturb', 'perturblin'):
        dt = ex.CFG['dt_true']; Y, _, _, _, _ = simulate(_MP, THETA_NOM, dt, ex.CFG['T'], A, np.arange(12), off=off, nbw=np.array([2.0]))
        return measure(Y, int(round(1.0/ex.CFG['fs']/dt)), ex.CFG['fs'])
    return ex.truth_data(THETA_NOM, A, off=off)
def law_of(method, p):
    if method in ('oracle', 'oracle_lin'): return PINCH if STUDY == 'pinch' else np.array([2.0])
    if method == 'dahl': return np.array([-1.0])
    if method == 'bw': return np.array([2.0])
    return np.r_[0.0, p[1:1+NW]]
def theta_of(method, p):
    th = THETA_NOM.copy(); th[3] = p[0]
    if method in ('nn_lin', 'oracle_lin', 'nn_linfix'): th[[0, 1, 4]] = p[1+NW:1+NW+3]
    return th
def sim(args):
    method, p, A, outidx, off = args
    return ex.model_output(theta_of(method, p), A, outidx, off=off, nbw=law_of(method, p))
def lm(method, p0, A, Yd, sig, pool, maxit=40, ridge=1e-2):
    free = [0] if method in ('oracle', 'dahl', 'bw') else ([0]+list(range(1+NW, 1+NW+3)) if method == 'oracle_lin' else (list(range(1+NW)) if method == 'nn_linfix' else list(range(len(p0)))))
    p = p0.copy(); lam = 1e-2; sg = sig[S5][:, None]
    def res(pp, Ym):
        r = ((Ym-Yd)/sg).ravel()
        if method in ('nn', 'nn_lin', 'nn_linfix'): r = np.r_[r, np.sqrt(ridge)*pp[1:1+NW]]
        return r
    r = res(p, sim((method, p, A, S5, 0.0))); cost = 0.5*r@r; hist = [cost]
    for it in range(maxit):
        h = 1e-3; Ys = pool.map(sim, [(method, p+np.eye(len(p))[k]*h, A, S5, 0.0) for k in free])
        J = np.array([(res(p+np.eye(len(p))[k]*h, Ys[i])-r)/h for i, k in enumerate(free)]).T
        g = J.T@r; H = J.T@J; ok = False
        for _ in range(8):
            dp = -np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H), 1e-9)), g)
            pn = p.copy(); pn[free] += dp
            if method in ('nn', 'nn_lin', 'nn_linfix'): pn[1:1+NW] = np.clip(pn[1:1+NW], -6, 6)
            rn = res(pn, sim((method, pn, A, S5, 0.0))); cn = 0.5*rn@rn
            if np.isfinite(cn) and cn < cost: p, r, cost = pn, rn, cn; lam = max(lam/3, 1e-8); ok = True; break
            lam *= 4
        hist.append(cost)
        if not ok or (hist[-2]-hist[-1]) < 1e-6*hist[-2]: break
    return p, cost, it+1
def evaluate(method, p, rho, pool):
    out = {}
    for tag, (off, mult) in {'heldout': (OFF_H, 1.0), 'x2amp': (OFF_H, 2.0)}.items():
        Ah = ex.amplitude(rho, off)*mult; Yt = truth(Ah, off=off); Yp = sim((method, p, Ah, ALL, off))
        out[tag] = float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt))
    return out
if __name__ == '__main__':
    rhos = [float(x) for x in sys.argv[2].split(',')]; seeds = [int(x) for x in sys.argv[3].split(',')]
    pool = mp.Pool(int(sys.argv[4])); res = []; t0 = time.time()
    methods = {'pinch': ('oracle', 'bw', 'nn'), 'perturb': ('oracle', 'dahl', 'nn'), 'jointlin': ('nn_lin',), 'perturblin': ('nn_lin',)}[STUDY]
    for rho in rhos:
        for seed in seeds:
            rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = truth(A); sig = ex.noise_sigma(Yc)
            Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
            dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35); w0 = rng.normal(0, 0.1, NW)
            if STUDY_TAG == 'perturblin_st': rng.normal(0, 0.1, 3)   # same start as nn_lin in run_o4_perturblin.py
            for method in methods:
                p0 = np.r_[THETA_NOM[3]+dFy, w0 if method in ('nn', 'nn_lin') else (np.zeros(NW) if method == 'oracle_lin' else [])]
                if method in ('nn_lin', 'oracle_lin'): p0 = np.r_[p0, THETA_NOM[[0, 1, 4]]+rng.normal(0, 0.1, 3)]
                t1 = time.time(); p1, c1, it1 = lm('nn_linfix', p0, A, Yd, sig, pool); p, cost, it = lm(method, p1, A, Yd, sig, pool); it += it1; ev = evaluate(method, p, rho, pool)
                rec = dict(study=STUDY_TAG, stage1_cost_floor=float(c1/(0.5*Yd.size)), method=method, rho=rho, seed=seed, lnFy_err=float(p[0]-THETA_NOM[3]), cost_floor=float(cost/(0.5*Yd.size)),
                           it=it, secs=time.time()-t1, p=p.tolist(), **ev)
                if method in ('nn_lin', 'oracle_lin'): rec['lin_err'] = (p[1+NW:1+NW+3]-THETA_NOM[[0, 1, 4]]).tolist()
                res.append(rec)
                print('%s rho=%.1f seed=%d %-7s lnFy err %+.3f cost/floor %.3f heldout %.2e x2amp %.2e (%d it, %.0fs)' % (
                    STUDY, rho, seed, method, rec['lnFy_err'], rec['cost_floor'], ev['heldout'], ev['x2amp'], it, rec['secs']), flush=True)
                json.dump(res, open('results_review/o4_%s.json' % STUDY_TAG, 'w'))
    print('elapsed %.1f min' % ((time.time()-t0)/60))
