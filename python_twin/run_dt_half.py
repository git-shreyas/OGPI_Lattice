"""Round-5 review, item 7: are the applied deliverables stable under halving the time step?
Recomputes, with the identification step dt_fit (and the data step dt_true = dt_fit/2) multiplied by DTFAC (default 0.5),
everything else unchanged (amplitudes calibrated as before, same smoothing EPS_S = 1e-3, layouts, noise convention):
  PART=theoryB  STRUCT=lattice|tower : stick-window Fisher quantities of theory_B.py (lambda, I_k, I_5, I_c, ratio) + cond(F)
  PART=map                            : lattice Fisher maps of run_o2_map.py (sd of the five log-parameters, T = 1, 2, 4, 8 s)
  PART=towermap                       : planar-tower map of run_tower_T.py (layout T5, Bouc-Wen n=2, T = 4, 8, 16, 32 s)
  PART=lintest  STRUCT=lattice|tower : linearity test of run_lintest.py (five noise realisations, seeds 1000+s)
DTFAC=1 reproduces the stored results (used as a check on a few jobs with SMOKE=1).
Run from python_twin/:  PART=... STRUCT=... python run_dt_half.py  -> results_review/dthalf_<part>[_<struct>][_dtfac<f>][_smoke].json"""
import os, sys
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
PART = os.environ.get('PART', 'theoryB'); STRUCT = os.environ.get('STRUCT', 'lattice')
DTFAC = float(os.environ.get('DTFAC', '0.5')); SMOKE = os.environ.get('SMOKE', '0') == '1'
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
if PART == 'map':
    import og_exp as ex
    from og_core import THETA_NOM
    LAY = [0, 4, 8, 10, 6]
elif PART == 'towermap' or STRUCT == 'tower':
    import og_exp_tower as ex; import og_exp_nn as _b
    from og_nn import THETA_NOM
    LAY = ex.LAY_T5
else:
    import og_exp_nn as ex
    from og_nn import THETA_NOM
    LAY = [0, 4, 8, 10, 6]
ex.CFG['dt_fit'] *= DTFAC; ex.CFG['dt_true'] *= DTFAC
MM = {2.0: 2, 4.0: 4, -1.0: 1, -2.0: 1}

def job_theoryB(a):
    law, rho = a; L = np.array([law]); A = ex.amplitude(rho); nd = ex._M['ndof'] if hasattr(ex, '_M') else ex.M['ndof']
    out = list(range(nd))
    F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=L)
    thl = THETA_NOM.copy(); thl[3] = np.log(1e7)
    f = lambda th: ex.model_output(th, A, out, nbw=L)
    ylin = f(thl); D = (y0-ylin)[LAY]
    J = ex.jac_fd(f, thl, [0, 1, 4])
    nt = y0.shape[1]; Js = np.concatenate([J[i*nt:(i+1)*nt] for i in LAY], axis=0)
    s = sig[LAY][0]
    Q, _ = np.linalg.qr(Js); d = D.ravel(); dperp = d-Q@(Q.T@d)
    lam = float(dperp@dperp)/s**2
    FS = F[LAY].sum(0)
    i4 = [0, 1, 3, 4]; F4 = FS[np.ix_(i4, i4)]
    I_k = 1.0/np.linalg.inv(F4)[2, 2]; I_5 = 1.0/np.linalg.inv(FS)[3, 3]; I_c = FS[3, 3]
    ev = np.linalg.eigvalsh(0.5*(FS+FS.T))
    return dict(law=law, rho=rho, m=MM[law], lam=lam, I_k=float(I_k), I_5=float(I_5), I_c=float(I_c), N=int(D.size),
                ratio=float(MM[law]**2*lam/I_k), cond=float(ev[-1]/max(ev[0], 1e-300)), dt_fit=ex.CFG['dt_fit'])

def job_map(a):
    law, T, rho = a; ex.CFG['T'] = T; ex._AMP_CACHE.clear()
    A = ex.amplitude(rho); F, _, _ = ex.channel_info(THETA_NOM, A, nbw=law); Fs = F[LAY].sum(0)
    ev = np.linalg.eigvalsh(0.5*(Fs+Fs.T))
    return dict(law=law, T=T, rho=rho, sd=np.sqrt(np.diag(np.linalg.pinv(Fs))).tolist(), cond=float(ev[-1]/max(ev[0], 1e-300)))

def job_towermap(a):
    T, rho = a
    if ex.CFG['T'] != T: ex.CFG['T'] = T; _b._AMP_CACHE.clear()
    A = ex.amplitude(rho); F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=np.array([2.0]))
    Fs = F[ex.LAY_T5].sum(0)
    return dict(T=T, rho=rho, sd=np.sqrt(np.diag(np.linalg.inv(Fs))).tolist(), sdc=float(1/np.sqrt(Fs[3, 3])))

def job_lintest(a):
    law, rho, seed = a; L = np.array([law]); A = ex.amplitude(rho)
    rng = np.random.default_rng(1000+seed)
    Yc = ex.truth_data(THETA_NOM, A, nbw=L); sig = ex.noise_sigma(Yc, 0.03)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[LAY]; sg = sig[LAY][:, None]
    th0 = THETA_NOM.copy(); th0[3] = np.log(1e7)
    res = lambda th: ((ex.model_output(th, A, LAY, nbw=L)-Yd)/sg).ravel()
    th, cost, nsim, it = ex.lm_fit(res, th0, [0, 1, 4], maxit=30)
    return dict(law=law, rho=rho, seed=seed, cost_floor=float(cost/(0.5*Yd.size)), theta=th.tolist(), it=it)

if __name__ == '__main__':
    t0 = time.time()
    if PART == 'theoryB':
        laws = [2.0, 4.0, -1.0, -2.0] if STRUCT == 'lattice' else [2.0, 4.0, -1.0]
        jobs = [(l, r) for l in laws for r in RHOS]; fn = job_theoryB
        if SMOKE: jobs = [(2.0, 0.5), (-1.0, 0.2)]
    elif PART == 'map':
        jobs = [(l, T, r) for l in (2.0, -1.0) for T in (1.0, 2.0, 4.0, 8.0) for r in RHOS]; fn = job_map
        if SMOKE: jobs = [(2.0, 4.0, 1.0), (-1.0, 1.0, 0.5)]
    elif PART == 'towermap':
        jobs = [(T, r) for T in (4.0, 8.0, 16.0, 32.0) for r in RHOS]; fn = job_towermap
        if SMOKE: jobs = [(4.0, 1.0)]
    elif PART == 'lintest':
        jobs = [(l, r, s) for l in (2.0, 4.0, -1.0) for r in RHOS for s in range(5)]; fn = job_lintest
        if SMOKE: jobs = [(-1.0, 0.35, 0), (2.0, 0.75, 1)]
    else:
        sys.exit('unknown PART')
    with mp.Pool(min(int(os.environ.get('NPROC', '8')), len(jobs))) as p: R = p.map(fn, jobs, chunksize=1)
    name = 'dthalf_%s%s%s%s' % (PART, '' if PART in ('map', 'towermap') else '_'+STRUCT,
                                '' if DTFAC == 0.5 else '_dtfac%g' % DTFAC, '_smoke' if SMOKE else '')
    json.dump(dict(dtfac=DTFAC, dt_fit=ex.CFG['dt_fit'], dt_true=ex.CFG['dt_true'], results=R),
              open('results_review/%s.json' % name, 'w'))
    for r in R: print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ('theta',)})
    print('%s: %d jobs, %.1f min' % (name, len(jobs), (time.time()-t0)/60))
