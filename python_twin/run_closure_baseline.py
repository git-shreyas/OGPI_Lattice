"""Round-5 review (v1): flexible parametric baselines for the neural closure (lattice, layout S5, 3% noise, T = 4 s,
data at dt_true = dt_fit/2), same data, slip-load starts, LM settings and restart rule as run_closure_more.py.

Methods (F_y always free):
  gbw   generalised Bouc-Wen  h = 1 - |z|^n (beta s + gamma), beta + gamma = 1 (saturation at |z| = 1, as in the closure's family);
        free shape parameters ln n in [0, ln 8] (n >= 1) and b in [-4, 4] with beta = 1/(1 + exp(-b)).
        Start n = 1, beta = 1/2 (Bouc-Wen n = 1).
  gdahl Dahl law with free exponent  dz = q (1 - z s)^i,  ln i in [0, ln 6] (i >= 1).  Start i = 1 (the closure's zero-weight law).
Truths: bw2 (main study), bw1, bw4, asym (n = 2, beta = 0.75, gamma = 0.25), dahl2.  gbw contains the four Bouc-Wen truths,
gdahl contains dahl2; each family is also fitted to the truths outside it (the wrong-family case).
Restart rule (Section 4.1): a fit above 1.5x the noise floor is restarted at most twice from a new slip-load start (same draw as the
closure's restarts) and new shape parameters (ln n ~ U(0, ln 4), b ~ N(0, 0.5); ln i ~ U(0, ln 3)); the lowest-cost fit is kept.
Per fit: ln F_y error, cost / noise floor, held-out and twice-amplitude errors (as the closure), max |h_fit - h_true| on the visited
z-range of the most loaded joint (both directions), Laplace sd of ln F_y from J^T J (central differences, no prior) and its coverage.
usage (from python_twin/):  python run_closure_baseline.py [RHOS] [SEEDS] [TRUTHS]  -> results_review/closure_baseline.json (+ .log)
SMOKE=1 -> 2 LM iterations, no restarts, *_smoke files."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM, hlaw
from run_closure_more import LAWS, S5, ALL, UNM, OFF_H, ZG, visited_z

SMOKE = os.environ.get('SMOKE') == '1'; MAXIT = 2 if SMOKE else 40
LO = {'gbw': np.array([0.0, -4.0]), 'gdahl': np.array([0.0])}
HI = {'gbw': np.array([np.log(8.0), 4.0]), 'gdahl': np.array([np.log(6.0)])}
START = {'gbw': np.array([0.0, 0.0]), 'gdahl': np.array([0.0])}
INFAM = {'gbw': ('bw1', 'bw2', 'bw4', 'asym'), 'gdahl': ('dahl2',)}

def law(method, q):
    """Joint-law parameter vector P for hlaw from the shape parameters q."""
    if method == 'gbw':
        n = np.exp(q[0]); be = 1.0/(1.0+np.exp(-q[1]))
        return np.array([200.0+n, be, 1.0-be])
    return np.array([-np.exp(q[0])])

def shape_of(method, q):
    if method == 'gbw': return dict(n=float(np.exp(q[0])), beta=float(1.0/(1.0+np.exp(-q[1]))))
    return dict(i=float(np.exp(q[0])))

def sim(args):
    method, p, A, outidx, off = args
    th = THETA_NOM.copy(); th[3] = p[0]
    return ex.model_output(th, A, outidx, off=off, nbw=law(method, p[1:]))

def clip(method, p):
    p = p.copy(); p[0] = np.clip(p[0], THETA_NOM[3]-10.0, THETA_NOM[3]+10.0); p[1:] = np.clip(p[1:], LO[method], HI[method]); return p

def lm(method, p0, A, Yd, sig, pool, maxit=MAXIT):
    """Levenberg-Marquardt as run_closure_more.lm (forward differences h = 1e-3, same damping schedule and stopping rule);
    at an upper bound the difference is taken backwards."""
    free = list(range(len(p0))); p = clip(method, p0); lam = 1e-2; sg = sig[S5][:, None]; h = 1e-3
    hi = np.r_[THETA_NOM[3]+10.0, HI[method]]
    res = lambda Ym: ((Ym-Yd)/sg).ravel()
    r = res(sim((method, p, A, S5, 0.0))); cost = 0.5*r@r; hist = [cost]
    for it in range(maxit):
        steps = [(-h if p[k]+h > hi[k] else h) for k in free]
        Ys = pool.map(sim, [(method, p+np.eye(len(p))[k]*steps[k], A, S5, 0.0) for k in free])
        J = np.array([(res(Ys[i])-r)/steps[k] for i, k in enumerate(free)]).T
        g = J.T@r; H = J.T@J; ok = False
        for _ in range(8):
            dp = -np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H), 1e-9)), g)
            pn = clip(method, p+dp)
            rn = res(sim((method, pn, A, S5, 0.0))); cn = 0.5*rn@rn
            if np.isfinite(cn) and cn < cost: p, r, cost = pn, rn, cn; lam = max(lam/3, 1e-8); ok = True; break
            lam *= 4
        hist.append(cost)
        if not ok or (hist[-2]-hist[-1]) < 1e-6*hist[-2]: break
    return p, float(cost), it+1

def evaluate(method, p, rho, truth):
    out = {}
    for tag, (off, mult) in {'heldout': (OFF_H, 1.0), 'x2amp': (OFF_H, 2.0)}.items():
        Ah = ex.amplitude(rho, off)*mult; Yt = ex.truth_data(THETA_NOM, Ah, off=off, nbw=LAWS[truth])
        Yp = sim((method, p, Ah, ALL, off))
        out[tag] = float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)); out[tag+'_unmeasured'] = float(np.linalg.norm((Yp-Yt)[UNM])/np.linalg.norm(Yt[UNM]))
    return out

def law_error(method, p, truth, vis):
    P = law(method, p[1:]); e = {}
    for s in ('1', '-1'):
        hf = np.array([hlaw(float(s), z, 1.0, P)[0] for z in ZG]); ht = np.array([hlaw(float(s), z, 1.0, LAWS[truth])[0] for z in ZG])
        ins = (ZG >= vis['lo'][s]) & (ZG <= vis['hi'][s])
        e[s] = float(np.abs(hf-ht)[ins].max()) if ins.any() else None
    return e

def laplace_sd(method, p, A, sig, pool):
    """Central differences, one-sided where a shape parameter sits within h of its bound (the law is undefined beyond it)."""
    n = len(p); h = 1e-3; sg = sig[S5][:, None]
    lo = np.r_[THETA_NOM[3]-10.0, LO[method]]; hi = np.r_[THETA_NOM[3]+10.0, HI[method]]
    up = [p+h*np.eye(n)[k] if p[k]+h <= hi[k] else p.copy() for k in range(n)]
    dn = [p-h*np.eye(n)[k] if p[k]-h >= lo[k] else p.copy() for k in range(n)]
    Ys = pool.map(sim, [(method, x, A, S5, 0.0) for x in up+dn])
    J = np.array([((Ys[k]-Ys[n+k])/(up[k][k]-dn[k][k])/sg).ravel() for k in range(n)]).T
    H = J.T@J; ev = np.linalg.eigvalsh(H)
    S = np.linalg.pinv(H) if ev.min() <= 1e-12*ev.max() else np.linalg.inv(H)
    return float(np.sqrt(max(S[0, 0], 0.0))), float(ev.min()/ev.max())

def restart_shape(method, r2):
    if method == 'gbw': return np.array([r2.uniform(0.0, np.log(4.0)), r2.normal(0.0, 0.5)])
    return np.array([r2.uniform(0.0, np.log(3.0))])

def fit(method, seed, A, Yd, sig, Yfloor, dFy, pool):
    p, cost, it = lm(method, np.r_[THETA_NOM[3]+dFy, START[method]], A, Yd, sig, pool); first = cost/Yfloor
    tries = [(first, it)]; best = (cost, p, it, 0)
    for k in (1, 2):
        if SMOKE or best[0]/Yfloor < 1.5: break
        r2 = np.random.default_rng(7000+100*seed+k)          # same slip-load restart draw as the closure
        q0 = np.r_[THETA_NOM[3]+r2.choice([-1, 1])*r2.uniform(0.15, 0.35), restart_shape(method, r2)]
        q, c2, it2 = lm(method, q0, A, Yd, sig, pool); tries.append((c2/Yfloor, it2))
        if c2 < best[0]: best = (c2, q, it2, k)
    return best, first, tries

def main(rhos, seeds, truths):
    sfx = ('_smoke' if SMOKE else '')+os.environ.get('OUTTAG', '')   # OUTTAG: separate files for parallel processes (merged afterwards)
    jf = 'results_review/closure_baseline%s.json' % sfx; log = open('results_review/closure_baseline%s.log' % sfx, 'a')
    out = json.load(open(jf))['runs'] if (os.environ.get('RESUME') == '1' and os.path.exists(jf)) else []
    done = {(r['truth'], r['rho'], r['seed'], r['method']) for r in out}
    def say(s): print(s, flush=True); log.write(s+'\n'); log.flush()
    say('== baseline  rhos %s  seeds %s  truths %s  smoke %s' % (rhos, seeds, truths, SMOKE)); t0 = time.time(); vis_cache = {}
    with mp.Pool(10) as pool:
        for truth in truths:
            for rho in rhos:
                if (truth, rho) not in vis_cache: vis_cache[(truth, rho)] = visited_z(rho, truth)
                vis = vis_cache[(truth, rho)]
                for seed in seeds:
                    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A, nbw=LAWS[truth])
                    sig = ex.noise_sigma(Yc); Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]; Yfloor = 0.5*Yd.size
                    dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35)
                    for method in ('gbw', 'gdahl'):
                        if (truth, rho, seed, method) in done: continue
                        t1 = time.time()
                        (cost, p, it, nre), first, tries = fit(method, seed, A, Yd, sig, Yfloor, dFy, pool)
                        sd, cnd = laplace_sd(method, p, A, sig, pool)
                        rec = dict(truth=truth, rho=rho, seed=seed, method=method, in_family=truth in INFAM[method], start_offset=float(dFy),
                                   lnFy_err=float(p[0]-THETA_NOM[3]), cost_floor=cost/Yfloor, it=it, restarts=nre, first_cost_floor=first,
                                   tries=tries, shape=shape_of(method, p[1:]), p=p.tolist(), sd_lnFy=sd, cond_inv=cnd,
                                   cover_lnFy=bool(abs(p[0]-THETA_NOM[3]) < 1.96*sd), h_err_in_max=law_error(method, p, truth, vis),
                                   **evaluate(method, p, rho, truth))
                        rec['secs'] = time.time()-t1; out.append(rec)
                        say('%s rho=%g seed=%d %-5s %s lnFy err %+.4f (sd %.1e) cost/floor %.3f heldout %.2e x2amp %.2e h err %.3f/%.3f shape %s it %d restarts %d (%.0fs)' % (
                            truth, rho, seed, method, 'IN ' if rec['in_family'] else 'out', rec['lnFy_err'], sd, rec['cost_floor'], rec['heldout'],
                            rec['x2amp'], rec['h_err_in_max']['1'], rec['h_err_in_max']['-1'],
                            ' '.join('%s=%.3f' % kv for kv in rec['shape'].items()), it, nre, rec['secs']))
                        json.dump(dict(z=ZG.tolist(), runs=out), open(jf, 'w'))
    say('ALLDONE baseline %.1f min' % ((time.time()-t0)/60))

if __name__ == '__main__':
    rhos = [float(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0.5, 2.0, 5.0]
    seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
    truths = sys.argv[3].split(',') if len(sys.argv) > 3 else ['bw2', 'bw1', 'bw4', 'asym', 'dahl2']
    main(rhos, seeds, truths)
