"""Restart protocol for stalled closure fits on the tower: a fit whose final cost exceeds 1.5x the noise floor is
restarted (same data, new random closure weights and slip-load start), at most twice; the lowest-cost fit is kept."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import run_tower_o4 as R
import og_exp_tower as ex
from og_nn import THETA_NOM
if __name__ == '__main__':
    main = json.load(open('tower_o4_main.json')); out = []; pool = mp.Pool(10); t0 = time.time()
    for rec in main:
        if rec['method'] != 'nn' or rec['cost']/rec['cost_floor'] < 1.5: continue
        rho, seed = rec['rho'], rec['seed']
        rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A); sig = ex.noise_sigma(Yc)
        Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[R.S5]
        best = dict(rec); best['restarts'] = 0; tries = []
        for k in (1, 2):
            r2 = np.random.default_rng(7000+100*seed+k)
            p0 = np.r_[THETA_NOM[3]+r2.choice([-1, 1])*r2.uniform(0.15, 0.35), r2.normal(0, 0.1, R.NW)]
            p, cost, nsim, it, hist = R.lm('nn', p0, A, Yd, sig, pool); tries.append(float(cost/rec['cost_floor']))
            print('rho=%.1f seed=%d restart %d: cost/floor %.3f lnFy err %+.4f (%d it)' % (rho, seed, k, cost/rec['cost_floor'], p[0]-THETA_NOM[3], it), flush=True)
            if cost < best['cost']:
                ev = R.evaluate('nn', p, rho, pool)
                best = dict(rec, lnFy_err=float(p[0]-THETA_NOM[3]), cost=float(cost), w=p[1:].tolist(), restarts=k, **ev)
            if best['cost']/best['cost_floor'] < 1.5: break
        best['restart_costs'] = tries; out.append(best)
        print('  -> kept: cost/floor %.3f heldout %.2e x2amp %.2e lnFy err %+.4f' % (best['cost']/best['cost_floor'], best['heldout'], best['x2amp'], best['lnFy_err']), flush=True)
    json.dump(out, open('tower_o4_restart.json', 'w')); print('elapsed %.1f min' % ((time.time()-t0)/60))
