"""Round-4 review: coverage of the 95% profile-likelihood interval of ln F_y at the identifiability boundary, with 30 noise
realisations per case, and with the data generated either at the identification time step ('same', only sampling error
remains) or at half of it ('half', as in the paper: data at dt_true = dt_fit/2).
Cases as run_profile3.py (lattice, layout S5, 3% relative noise, T = 4 s): Bouc-Wen n=2 at rho = 0.75, 1; Dahl i=1 at
rho = 0.5, 0.75, 1.
Coverage needs only Delta chi2 at the truth: Delta chi2(truth) = 2 (cost of the fit with ln F_y fixed at the truth - cost of
the unconstrained fit). The unconstrained fit (all five log-parameters) is started at the truth and at the truth with ln F_y
moved by +2 and -2 marginal CRB sd, and re-polished from the best; the constrained fit (four parameters) is started at the
truth and at the unconstrained optimum with ln F_y reset to the truth. The lowest cost of each is kept. Starting at the
truth favours the basin of the truth; the coverage reported is that of the local likelihood region.
Also: Wald coverage |ln F_hat - ln F_y| < 1.96 x marginal CRB sd (results_review/profile_lnFy.json), and the gradient norm
of the cost at the unconstrained optimum and the Newton decrement (central differences, h = 1e-4).
Both fits are polished by Gauss-Newton steps with central differences (h = 1e-4) until the Newton decrement is below 0.02
(at most 10 steps), because LM (forward differences, relative cost tolerance 1e-6) stops 0.3-0.7 sd from the optimum. If the constrained fit
ends below the unconstrained one, the unconstrained fit is restarted from the constrained optimum.
Run from python_twin/:  python run_profile_cov.py  -> results_review/profile_cov.json (+ .log)"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, multiprocessing as mp
from scipy.stats import beta, binom
import og_exp_nn as ex
from og_nn import THETA_NOM
S5 = [0, 4, 8, 10, 6]; LAWS = {'BW n=2': 2.0, 'Dahl i=1': -1.0}; CHI = 3.841; NREAL = 30
CASES = [('BW n=2', 0.75), ('BW n=2', 1.0), ('Dahl i=1', 0.5), ('Dahl i=1', 0.75), ('Dahl i=1', 1.0)]
def law_arg(v): return v if v > 0 else np.array([v])

def gn_polish(resid, th, free, h=1e-4, maxit=10, tol=0.02):
    """Gauss-Newton polish with central differences: steps accepted only if the cost falls; stops when the Newton
    decrement sqrt(g^T (J^T J)^-1 g) is below tol. Returns theta, cost, decrement."""
    th = th.copy(); r = resid(th); cost = 0.5*r@r; dec = np.inf
    for it in range(maxit+1):
        J = []
        for k in free:
            d = np.zeros_like(th); d[k] = h; J.append((resid(th+d)-resid(th-d))/(2*h))
        J = np.array(J).T; g = J.T@r; Hm = J.T@J; step = -np.linalg.solve(Hm, g); dec = float(np.sqrt(max(-g@step, 0.0)))
        if dec < tol or it == maxit: break
        ok = False
        for a in (1.0, 0.5, 0.25, 0.1):
            thn = th.copy(); thn[free] = np.clip(th[free]+a*step, ex.LO[free], ex.HI[free]); rn = resid(thn); cn = 0.5*rn@rn
            if cn < cost: th, r, cost, ok = thn, rn, cn, True; break
        if not ok: break
    return th, cost, dec

def task(args):
    law, rho, seed, mode, sdw = args; t0 = time.time()
    rng = np.random.default_rng(91000+seed+100*[c for c in CASES].index((law, rho))+(0 if mode == 'same' else 50000))
    nbw = law_arg(LAWS[law]); A = ex.amplitude(rho)
    if mode == 'same': Yc = ex.model_output(THETA_NOM, A, np.arange(ex._M['ndof']), nbw=nbw)
    else: Yc = ex.truth_data(THETA_NOM, A, nbw=nbw)
    sig = ex.noise_sigma(Yc); Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    def resid(th): return ((ex.model_output(th, A, S5, nbw=nbw)-Yd)/sig[S5][:, None]).ravel()
    pt = THETA_NOM[3]; best = None
    for d in (0.0, 2*sdw, -2*sdw):
        th0 = THETA_NOM.copy(); th0[3] = np.clip(pt+d, ex.LO[3]+0.01, ex.HI[3]-0.01)
        th, c, _, _ = ex.lm_fit(resid, th0, [0, 1, 2, 3, 4], maxit=60)
        if best is None or c < best[1]: best = (th, c)
    th, c, _, _ = ex.lm_fit(resid, best[0], [0, 1, 2, 3, 4], maxit=30)
    if c < best[1]: best = (th, c)
    th, c, _ = gn_polish(resid, best[0], [0, 1, 2, 3, 4])
    if c < best[1]: best = (th, c)
    thh, ch = best
    cp = None; thp = None
    for th0 in (THETA_NOM.copy(), np.r_[thh[:3], pt, thh[4]]):
        th0[3] = pt; th, c, _, _ = ex.lm_fit(resid, th0, [0, 1, 2, 4], maxit=60)
        th2, c2, decp = gn_polish(resid, th, [0, 1, 2, 4])
        if c2 < c: th, c = th2, c2
        if cp is None or c < cp: cp, thp, dec_p = c, th, decp
    restarted = False
    if cp < ch:                                       # unconstrained fit stalled above the constrained one: restart from it
        restarted = True; th, c, _, _ = ex.lm_fit(resid, thp, [0, 1, 2, 3, 4], maxit=60)
        th2, c2, _ = gn_polish(resid, th, [0, 1, 2, 3, 4])
        if c2 < c: th, c = th2, c2
        thh, ch = (th, c) if c < cp else (thp, cp)
    # stationarity at the unconstrained optimum: gradient g = J^T r and Newton decrement sqrt(g^T (J^T J)^-1 g)
    # (forward differences, h = 1e-3); the decrement is the distance to the Gauss-Newton optimum in units of the sd
    r0 = resid(thh); J = []
    for k in range(5):
        dd = np.zeros(5); dd[k] = 1e-4; J.append((resid(thh+dd)-resid(thh-dd))/2e-4)
    J = np.array(J).T; g = J.T@r0; dec = float(np.sqrt(max(g@np.linalg.lstsq(J.T@J, g, rcond=None)[0], 0.0)))
    d2 = 2*(cp-ch)
    return dict(law=law, rho=rho, seed=seed, mode=mode, lnFy_err=float(thh[3]-pt), dchi2_truth=float(d2), cost_min=float(ch),
                cost_floor=float(0.5*Yd.size), grad=np.asarray(g).tolist(), newton_dec=dec, newton_dec_constrained=dec_p, restarted=restarted, sd_wald=sdw, cover_profile=bool(d2 < CHI),
                cover_wald=bool(abs(thh[3]-pt) < 1.96*sdw), secs=time.time()-t0)

def summary(R):
    out = []
    for mode in ('same', 'half'):
        for law, rho in CASES + [('all', None)]:
            x = [r for r in R if r['mode'] == mode and (law == 'all' or (r['law'] == law and r['rho'] == rho))]
            if not x: continue
            n = len(x); kp = sum(r['cover_profile'] for r in x); kw = sum(r['cover_wald'] for r in x)
            ci = lambda k: (float(beta.ppf(0.025, k, n-k+1)) if k > 0 else 0.0, float(beta.ppf(0.975, k+1, n-k)) if k < n else 1.0)
            out.append(dict(mode=mode, law=law, rho=rho, n=n, profile=kp, wald=kw, ci_profile=ci(kp), ci_wald=ci(kw),
                            p_low_profile=float(binom.cdf(kp, n, 0.95)), p_low_wald=float(binom.cdf(kw, n, 0.95)),
                            sd_err=float(np.std([r['lnFy_err'] for r in x], ddof=1)), mean_err=float(np.mean([r['lnFy_err'] for r in x])),
                            sd_wald=float(x[0]['sd_wald']), median_dchi2=float(np.median([r['dchi2_truth'] for r in x])),
                            median_cost_ratio=float(np.median([r['cost_min']/r['cost_floor'] for r in x])),
                            max_newton_dec=float(max(r['newton_dec'] for r in x)), n_restarted=int(sum(r['restarted'] for r in x))))
    return out

if __name__ == '__main__':
    t0 = time.time(); D = json.load(open('results_review/profile_lnFy.json'))
    CRB = {(c['law'], c['rho']): c['sd_marg'] for c in D['crb']}
    jobs = [(law, rho, s, mode, CRB[(law, rho)]) for mode in ('same', 'half') for law, rho in CASES for s in range(NREAL)]
    R = []
    with mp.Pool(10) as pool:
        for res in pool.imap_unordered(task, jobs):
            R.append(res)
            print('%s %-8s rho=%.2f seed=%2d  err %+.4f  dchi2(truth) %6.2f  cost/floor %.3f  |g| %.2e  Newton dec %.2e  restart %s  %.0fs' % (
                res['mode'], res['law'], res['rho'], res['seed'], res['lnFy_err'], res['dchi2_truth'], res['cost_min']/res['cost_floor'],
                np.linalg.norm(res['grad']), res['newton_dec'], res['restarted'], res['secs']), flush=True)
            if len(R) % 20 == 0: json.dump(dict(runs=R), open('results_review/profile_cov.json', 'w'))
    S = summary(R)
    json.dump(dict(runs=R, summary=S, cases=CASES, nreal=NREAL, noise=0.03, T=4.0), open('results_review/profile_cov.json', 'w'), indent=0)
    for s in S:
        print('%s %-8s rho=%s  n=%d  profile %d/%d (CI %.2f-%.2f, P %.3g)  Wald %d/%d (P %.3g)  sd(err) %.4f vs CRB %.4f  mean err %+.4f' % (
            s['mode'], s['law'], s['rho'], s['n'], s['profile'], s['n'], *s['ci_profile'], s['p_low_profile'], s['wald'], s['n'],
            s['p_low_wald'], s['sd_err'], s['sd_wald'], s['mean_err']))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
