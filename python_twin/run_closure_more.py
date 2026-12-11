"""Round-4 review, remaining open runs for the neural closure (lattice, layout S5, 3% noise, T = 4 s, data at dt_true = dt_fit/2,
same data and starts as the main closure study run_o4.py, restart rule of Section 4.1: a fit above 1.5x the noise floor is
restarted from new weights and slip-load start, at most twice, the lowest-cost fit kept).

STUDY = laws  : further truths for the closure. 'bw1' Bouc-Wen n = 1, 'bw4' Bouc-Wen n = 4, 'asym' asymmetric Bouc-Wen
                (n = 2, beta = 0.75, gamma = 0.25; beta + gamma = 1), 'dahl2' Dahl i = 2. Methods: oracle (true law, F_y free),
                mis (misspecified fixed law, F_y free: Dahl i = 1 for the Bouc-Wen truths, Bouc-Wen n = 2 for Dahl i = 2) and nn.
                For the final nn fit: error of the learned rate factor against the true one on the visited z-range of the most
                loaded joint, and the Laplace band (ridge 1e-2) with its coverage of the true law and of ln F_y.
STUDY = laws2_*: truths inside the closure's family but outside generalised Bouc-Wen and free-exponent Dahl (env LAWS2,
                default 'mix14,tc24'): 'mix14' two-stage law h = 1 - (|z|/2 + |z|^4/2)(s/2 + 1/2); 'tc24' tension-compression law, n = 2
                for z >= 0 and n = 4 for z < 0. Methods and outputs as for 'laws'.
STUDY = start1: truth Bouc-Wen n = 2; slip-load start offset by exactly +1 and by -1 in ln F_y (instead of +-U(0.15, 0.35)),
                same weights start; methods oracle and nn (restarts keep the offset).
STUDY = ridge : truth Bouc-Wen n = 2; nn refitted with ridge gamma = 1e-3 and 1e-1 (prior sd 31.6 and 3.16 on the weights), same
                data and starts as the main study; Laplace band with the same gamma, coverage of the true law inside/outside
                the visited z-range, median band sd, Laplace sd of ln F_y.
Bound: ln F_y is kept within +-10 of nominal in every LM step. Added after the first 'laws' run overflowed (misspecified
Dahl law, Bouc-Wen n = 4 truth, rho = 0.5: ln F_y drifted past +29 and the operator divided by zero); RESUME=1 keeps the
finished records whose |ln F_y error| < 10 and redoes the rest.
usage (from python_twin/):  python run_closure_more.py STUDY [RHOS] [SEEDS]  -> results_review/closure_STUDY.json (+ .log)"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM, hlaw, simulate, params_from_theta, joint_local, ALPHA
S5 = [0, 4, 8, 10, 6]; ALL = list(range(12)); UNM = [i for i in ALL if i not in S5]; OFF_H = 0.37; NW = 25
ZG = np.linspace(-0.98, 0.98, 99); M_ = ex._M
LAWS = {'bw2': np.array([2.0]), 'bw1': np.array([1.0]), 'bw4': np.array([4.0]), 'asym': np.array([202.0, 0.75, 0.25]),
        'dahl2': np.array([-2.0]), 'dahl1': np.array([-1.0]),
        'mix14': np.array([301.0, 0.5, 1.0, 4.0]), 'tc24': np.array([302.0, 2.0, 4.0])}   # inside the closure's family, outside gBW and gDahl
MIS = {'bw1': 'dahl1', 'bw4': 'dahl1', 'asym': 'dahl1', 'dahl2': 'bw2', 'bw2': 'dahl1', 'mix14': 'dahl1', 'tc24': 'dahl1'}
SMOKE = os.environ.get('SMOKE') == '1'; MAXIT = 2 if SMOKE else 40

def law_of(method, p, truth):
    if method == 'oracle': return LAWS[truth]
    if method == 'mis': return LAWS[MIS[truth]]
    return np.r_[0.0, p[1:1+NW]]
def sim(args):
    method, p, A, outidx, off, truth = args
    th = THETA_NOM.copy(); th[3] = p[0]
    return ex.model_output(th, A, outidx, off=off, nbw=law_of(method, p, truth))

def lm(method, p0, A, Yd, sig, pool, truth, ridge=1e-2, maxit=MAXIT):
    """Levenberg-Marquardt exactly as run_o4.lm (forward differences, h = 1e-3, weights clipped to +-6)."""
    free = [0] if method != 'nn' else list(range(1+NW))
    p = p0.copy(); lam = 1e-2; sg = sig[S5][:, None]
    def res(pp, Ym):
        r = ((Ym-Yd)/sg).ravel()
        if method == 'nn': r = np.r_[r, np.sqrt(ridge)*pp[1:]]
        return r
    r = res(p, sim((method, p, A, S5, 0.0, truth))); cost = 0.5*r@r; hist = [cost]
    for it in range(maxit):
        h = 1e-3; Ys = pool.map(sim, [(method, p+np.eye(len(p))[k]*h, A, S5, 0.0, truth) for k in free])
        J = np.array([(res(p+np.eye(len(p))[k]*h, Ys[i])-r)/h for i, k in enumerate(free)]).T
        g = J.T@r; H = J.T@J; ok = False
        for _ in range(8):
            dp = -np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H), 1e-9)), g)
            pn = p.copy(); pn[free] += dp
            if method == 'nn': pn[1:] = np.clip(pn[1:], -6, 6)
            pn[0] = np.clip(pn[0], THETA_NOM[3]-10.0, THETA_NOM[3]+10.0)   # bound added after an overflow (see docstring)
            rn = res(pn, sim((method, pn, A, S5, 0.0, truth))); cn = 0.5*rn@rn
            if np.isfinite(cn) and cn < cost: p, r, cost = pn, rn, cn; lam = max(lam/3, 1e-8); ok = True; break
            lam *= 4
        hist.append(cost)
        if not ok or (hist[-2]-hist[-1]) < 1e-6*hist[-2]: break
    return p, float(cost), it+1

def evaluate(method, p, rho, truth):
    out = {}
    for tag, (off, mult) in {'heldout': (OFF_H, 1.0), 'x2amp': (OFF_H, 2.0)}.items():
        Ah = ex.amplitude(rho, off)*mult; Yt = ex.truth_data(THETA_NOM, Ah, off=off, nbw=LAWS[truth])
        Yp = sim((method, p, Ah, ALL, off, truth))
        out[tag] = float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)); out[tag+'_unmeasured'] = float(np.linalg.norm((Yp-Yt)[UNM])/np.linalg.norm(Yt[UNM]))
    return out

def hcurve(P, s): return np.array([hlaw(float(s), z, 1.0, P)[0] for z in ZG])

def visited_z(rho, truth):
    """z history of the most loaded joint on the true trajectory (identification time step), as run_laplace_closure.visited_z."""
    DT = ex.CFG['dt_fit']; T = ex.CFG['T']; A = ex.amplitude(rho); ns = int(round(T/DT)); P = LAWS[truth]
    Y, _, _, _, ag = simulate(M_, THETA_NOM, DT, T, A, np.arange(M_['ndof']), nbw=P); Npk = simulate.last['Npk']
    a = Y-ag[None, :]*M_['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
    for n in range(ns):
        v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
    isj = np.where(M_['isj'] == 1)[0]; e = isj[np.argmax(Npk[isj])]
    def elong(uu):
        i, j = M_['conn'][e]
        ui = [uu[M_['dofmap'][i, c]] if M_['dofmap'][i, c] >= 0 else 0.0 for c in (0, 1)]
        uj = [uu[M_['dofmap'][j, c]] if M_['dofmap'][j, c] >= 0 else 0.0 for c in (0, 1)]
        return np.hypot(M_['X'][j, 0]+uj[0]-M_['X'][i, 0]-ui[0], M_['X'][j, 1]+uj[1]-M_['X'][i, 1]-ui[1])-M_['L0'][e]
    el = np.array([elong(u[:, k]) for k in range(ns+1)])
    kb, kj, Fy, xi = params_from_theta(M_, THETA_NOM); dj = 0.0; z = 0.0; dprev = 0.0; zs = []; ss = []
    for d in el:
        _, _, djn, zn = joint_local(d, dprev, dj, z, kb[e], kj[e], Fy, ALPHA, P)
        ss.append(np.sign(djn-dj)); zs.append(zn); dj, z, dprev = djn, zn, d
    zs = np.array(zs); ss = np.array(ss)
    return dict(lo={'1': float(zs[ss > 0].min()), '-1': float(zs[ss < 0].min())}, hi={'1': float(zs[ss > 0].max()), '-1': float(zs[ss < 0].max())})

def laplace(p, A, sig, pool, truth, vis, ridge):
    """Laplace band as run_laplace_closure.py (central differences h = 1e-3, H = J^T J + ridge diag(0, I))."""
    n = len(p); h = 1e-3; sg = sig[S5][:, None]
    Ys = pool.map(sim, [('nn', p+h*np.eye(n)[k], A, S5, 0.0, truth) for k in range(n)]+[('nn', p-h*np.eye(n)[k], A, S5, 0.0, truth) for k in range(n)])
    J = np.array([((Ys[k]-Ys[n+k])/(2*h)/sg).ravel() for k in range(n)]).T
    H = J.T@J; H[1:, 1:] += ridge*np.eye(NW); S = np.linalg.inv(H); band = {}
    for s in ('1', '-1'):
        P = np.r_[0.0, p[1:]]; hw = hcurve(P, int(s)); ht = hcurve(LAWS[truth], int(s)); g = []
        for k in range(NW):
            dw = np.zeros(NW+1); dw[1+k] = 1e-5; g.append((hcurve(P+dw, int(s))-hcurve(P-dw, int(s)))/2e-5)
        g = np.array(g); sd = np.sqrt(np.einsum('kz,kl,lz->z', g, S[1:, 1:], g))
        ins = (ZG >= vis['lo'][s]) & (ZG <= vis['hi'][s]); cov = np.abs(hw-ht) <= 1.96*sd; err = np.abs(hw-ht)
        band[s] = dict(h=hw.tolist(), htrue=ht.tolist(), sd=sd.tolist(), inside=ins.tolist(),
                       cover_in=float(cov[ins].mean()) if ins.any() else None, cover_out=float(cov[~ins].mean()) if (~ins).any() else None,
                       sd_in_med=float(np.median(sd[ins])) if ins.any() else None, sd_out_med=float(np.median(sd[~ins])) if (~ins).any() else None,
                       err_in_max=float(err[ins].max()) if ins.any() else None, err_in_med=float(np.median(err[ins])) if ins.any() else None)
    return dict(sd_lnFy=float(np.sqrt(S[0, 0])), band=band)

def fit_nn(rho, seed, A, Yd, sig, Yfloor, p0, pool, truth, ridge, restart_start):
    """nn fit plus the restart rule; returns the kept fit and the history of tries."""
    p, cost, it = lm('nn', p0, A, Yd, sig, pool, truth, ridge); first = cost/Yfloor; tries = [(first, it)]; best = (cost, p, it, 0)
    for k in (1, 2):
        if SMOKE or best[0]/Yfloor < 1.5: break
        r2 = np.random.default_rng(7000+100*seed+k)
        q0 = np.r_[THETA_NOM[3]+restart_start(r2), r2.normal(0, 0.1, NW)]
        q, c2, it2 = lm('nn', q0, A, Yd, sig, pool, truth, ridge); tries.append((c2/Yfloor, it2))
        if c2 < best[0]: best = (c2, q, it2, k)
    return best, first, tries

def main(study, rhos, seeds):
    log = open('results_review/closure_%s%s.log' % (study, '_smoke' if SMOKE else ''), 'a'); t0 = time.time(); out = []; vis_cache = {}
    jf = 'results_review/closure_%s%s.json' % (study, '_smoke' if SMOKE else '')
    if os.environ.get('RESUME') == '1' and os.path.exists(jf):     # keep finished records that never reached the new bound
        out = [r for r in json.load(open(jf))['runs'] if abs(r['lnFy_err']) < 10.0]
    done = {(r['truth'], r['rho'], r['seed'], r['method'], r['ridge'], r['start_offset']) for r in out}
    def say(s): print(s, flush=True); log.write(s+'\n'); log.flush()
    say('== %s  rhos %s  seeds %s  smoke %s' % (study, rhos, seeds, SMOKE))
    if study == 'laws': cases = [(tr, None) for tr in ('bw1', 'bw4', 'asym', 'dahl2')]
    elif study.startswith('laws2'): cases = [(tr, None) for tr in os.environ.get('LAWS2', 'mix14,tc24').split(',')]
    elif study == 'start1': cases = [('bw2', sgn) for sgn in (+1, -1)]
    else: cases = [('bw2', g) for g in (1e-3, 1e-1)]
    with mp.Pool(10) as pool:
        for truth, opt in cases:
            for rho in rhos:
                key = (truth, rho)
                if key not in vis_cache: vis_cache[key] = visited_z(rho, truth)
                vis = vis_cache[key]
                for seed in seeds:
                    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A, nbw=LAWS[truth])
                    sig = ex.noise_sigma(Yc); Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]; Yfloor = 0.5*Yd.size
                    dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35); w0 = rng.normal(0, 0.1, NW)
                    ridge = opt if study == 'ridge' else 1e-2
                    if study == 'start1':
                        dFy = float(opt); rs = (lambda r2, s_=float(opt): s_)
                    else:
                        rs = (lambda r2: r2.choice([-1, 1])*r2.uniform(0.15, 0.35))
                    methods = {'laws': ('oracle', 'mis', 'nn'), 'start1': ('oracle', 'nn'), 'ridge': ('nn',)}.get(study, ('oracle', 'mis', 'nn'))
                    for method in methods:
                        if (truth, rho, seed, method, ridge, float(dFy)) in done: continue
                        t1 = time.time(); rec = dict(study=study, truth=truth, rho=rho, seed=seed, method=method, ridge=ridge, start_offset=float(dFy))
                        if method == 'nn':
                            (cost, p, it, nre), first, tries = fit_nn(rho, seed, A, Yd, sig, Yfloor, np.r_[THETA_NOM[3]+dFy, w0], pool, truth, ridge, rs)
                            rec.update(first_cost_floor=first, tries=tries, restarts=nre, w=p[1:].tolist())
                        else:
                            p, cost, it = lm(method, np.r_[THETA_NOM[3]+dFy], A, Yd, sig, pool, truth)
                        rec.update(lnFy_err=float(p[0]-THETA_NOM[3]), cost_floor=cost/Yfloor, it=it, **evaluate(method, p, rho, truth))
                        if method == 'nn':
                            L = laplace(p, A, sig, pool, truth, vis, ridge); rec.update(sd_lnFy=L['sd_lnFy'], band=L['band'], visited=vis)
                            rec['cover_lnFy'] = bool(abs(rec['lnFy_err']) < 1.96*L['sd_lnFy'])
                        rec['secs'] = time.time()-t1; out.append(rec)
                        extra = ''
                        if method == 'nn':
                            b = rec['band']
                            extra = ' | first %.2f restarts %d | h err in (max) %.3f/%.3f  band cover in %.2f/%.2f out %s/%s  sd in %.3f/%.3f  sd lnFy %.2e' % (
                                rec['first_cost_floor'], rec['restarts'], b['1']['err_in_max'], b['-1']['err_in_max'], b['1']['cover_in'], b['-1']['cover_in'],
                                None if b['1']['cover_out'] is None else round(b['1']['cover_out'], 2), None if b['-1']['cover_out'] is None else round(b['-1']['cover_out'], 2),
                                b['1']['sd_in_med'], b['-1']['sd_in_med'], rec['sd_lnFy'])
                        say('%s %s %s rho=%g seed=%d %-6s lnFy err %+.4f cost/floor %.3f heldout %.2e x2amp %.2e it %d (%.0fs)%s' % (
                            study, truth, '' if opt is None else 'opt=%g' % opt, rho, seed, method, rec['lnFy_err'], rec['cost_floor'],
                            rec['heldout'], rec['x2amp'], it, rec['secs'], extra))
                        json.dump(dict(study=study, z=ZG.tolist(), runs=out), open('results_review/closure_%s%s.json' % (study, '_smoke' if SMOKE else ''), 'w'))
    say('ALLDONE %s %.1f min' % (study, (time.time()-t0)/60))

if __name__ == '__main__':
    study = sys.argv[1]
    rhos = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.5, 2.0, 5.0]
    seeds = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0, 1, 2, 3, 4]
    main(study, rhos, seeds)
