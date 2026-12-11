"""Numerical check of Proposition C (joint-to-joint scatter of the slip load) on the tower, Bouc-Wen n = 2, layout T5.
Per-joint sensitivities s_e = d y / d ln F_{y,e} (central differences, h = 1e-3) of the measured channels give
  (i)   sum rule      sum_e s_e = s_F                      (chain rule; checks the numerics)
  (ii)  weights       w_e = s_F^T s_e / ||s_F||^2,  sum_e w_e = 1
        prediction    ln F_hat - ln F_y = sum_e w_e ln f_e  -> compared with the 45 fits of run_tower_het.py
  (iii) misfit        c - 1 ~ (ln f^T G ln f - 1)/N,   G = S^T P_perp S / sigma^2
        detectability COV_min(rho) at threshold c* from E[ln f^T G ln f] = s^2 tr G
  (iv)  identifiability of slip loads per bracing panel (8 groups) with (s_c, s_b, xi) free, kappa known."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import og_exp_tower as ex
import og_het as H
from og_nn import THETA_NOM, measure
M = ex.M; LAW = np.array([2.0]); S = ex.LAY_T5; J = np.where(M['isj'] == 1)[0]; h = 1e-3
RHOS = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]
def out(theta, A, fyfac=None, chans=None):
    Y, _, _, _, _ = H.simulate(M, theta, ex.CFG['dt_fit'], ex.CFG['T'], A, ex.ALL if chans is None else chans, nbw=LAW, fyfac=fyfac)
    return measure(Y, int(round(1.0/ex.CFG['fs']/ex.CFG['dt_fit'])), ex.CFG['fs'])
def sens(a):
    rho, kind, idx = a; A = ex.amplitude(rho)
    if kind == 'joint':
        fp = np.ones(M['nb']); fm = np.ones(M['nb']); fp[idx] = np.exp(h); fm[idx] = np.exp(-h)
        return rho, kind, idx, ((out(THETA_NOM, A, fp)-out(THETA_NOM, A, fm))/(2*h))
    d = np.zeros(5); d[idx] = h
    return rho, kind, idx, ((out(THETA_NOM+d, A)-out(THETA_NOM-d, A))/(2*h))
if __name__ == '__main__':
    t0 = time.time()
    jobs = [(r, 'joint', int(e)) for r in RHOS for e in J]+[(r, 'theta', i) for r in RHOS for i in (0, 1, 3, 4)]
    with mp.Pool(10) as p: R = p.map(sens, jobs)
    sig = {r: ex.noise_sigma(out(THETA_NOM, ex.amplitude(r)))[0] for r in RHOS}
    het = json.load(open('results_tower/tower_het.json')); res = {}
    pan = {l: [e for e in J if e in (24+2*l, 25+2*l, 16+l)] for l in range(8)}   # diagonals + horizontal of panel l
    lay_opt = [x for x in json.load(open('results_tower/tower_sensors.json')) if x['rho'] == 2.0 and x['k'] == 5][0]['greedy']
    for rho in RHOS:
        Sfull = {e: next(x[3] for x in R if x[0] == rho and x[1] == 'joint' and x[2] == e) for e in J}
        Th = {i: next(x[3] for x in R if x[0] == rho and x[1] == 'theta' and x[2] == i) for i in (0, 1, 3, 4)}
        vec = lambda Y, lay=S: Y[lay].ravel()
        Sm = np.array([vec(Sfull[e]) for e in J]).T; sF = vec(Th[3]); N = Sm.shape[0]; s2 = sig[rho]**2
        sumrule = float(np.linalg.norm(Sm.sum(1)-sF)/np.linalg.norm(sF))
        w = Sm.T@sF/(sF@sF)
        Pp = np.eye(N)-np.outer(sF, sF)/(sF@sF); G = Sm.T@(Pp@Sm)/s2
        rec = dict(sumrule=sumrule, w=w.tolist(), trG=float(np.trace(G)), N=N, wsum=float(w.sum()))
        if rho in (0.75, 2.0, 5.0):
            pr, ob, cp, co = [], [], [], []
            for q in [x for x in het if x['rho'] == rho]:
                rng = np.random.default_rng(500+q['real']); s = np.sqrt(np.log(1+q['cov']**2)); lf = s*rng.standard_normal(len(J))
                pr.append(float(w@lf)); ob.append(q['lnFy_err']); cp.append(float((N-1+lf@G@lf)/N)); co.append(q['cost_floor'])
            rec.update(pred=pr, obs=ob, cpred=cp, cobs=co)
        # panel-group identifiability with (s_c, s_b, xi) free, kappa known; two layouts
        for tag, lay in (('T5', S), ('Dopt', lay_opt)):
            Sg = np.array([np.sum([vec(Sfull[e], lay) for e in pan[l]], axis=0) for l in range(8)]).T
            Lin = np.array([vec(Th[i], lay) for i in (0, 1, 4)]).T
            Jg = np.c_[Sg, Lin]; Fg = Jg.T@Jg/s2
            try: sdg = np.sqrt(np.diag(np.linalg.inv(Fg)))[:8]
            except np.linalg.LinAlgError: sdg = np.full(8, np.inf)
            rec['sd_panel_'+tag] = sdg.tolist()
        res[str(rho)] = rec
        print('rho %.2f  sum-rule err %.1e  sum w %.4f  w range [%.3f, %.3f]  trG %.2e' % (rho, sumrule, w.sum(), w.min(), w.max(), rec['trG']))
        if 'pred' in rec:
            pr, ob = np.array(rec['pred']), np.array(rec['obs'])
            print('   ln F_hat: corr(pred, fit) %.3f  rms diff %.3f   cost: corr %.3f' % (np.corrcoef(pr, ob)[0, 1], np.sqrt(np.mean((pr-ob)**2)), np.corrcoef(rec['cpred'], rec['cobs'])[0, 1]))
            for cv in (0.1, 0.2, 0.3):
                idx = [i for i, q in enumerate([x for x in het if x['rho'] == rho]) if q['cov'] == cv]
                print('     COV %.1f: cost pred %s | obs %s' % (cv, np.round(np.array(rec['cpred'])[idx], 1), np.round(np.array(rec['cobs'])[idx], 1)))
        print('   sd(ln F_y, panel) T5  :', ' '.join('%.1e' % v for v in rec['sd_panel_T5']))
        print('   sd(ln F_y, panel) Dopt:', ' '.join('%.1e' % v for v in rec['sd_panel_Dopt']))
    json.dump(res, open('results_theory/theoryC_tower.json', 'w')); print('elapsed %.0fs' % (time.time()-t0))
