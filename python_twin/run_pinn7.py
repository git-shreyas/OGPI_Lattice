"""Matched comparison (20 Dec 2026): soft-penalty PINN with the closure's sign-smoothing rate and restart rule.
Differences from run_pinn4.py: the sign in the rate law is smoothed at v0 = 1.6 delta_y/s (the identification model's rate on the
lattice, eps*delta_y/dt with eps = 1e-3, dt = 6.25e-4 s) instead of 0.05 delta_y/s, and each (seed, try) is one process, try k = 0
being the first fit and k = 1, 2 the restarts of the closure's rule (same data, new slip-load start, closure weights and network,
drawn as in run_closure_more.py). The rule itself (a fit above 1.5x the noise floor is restarted at most twice, the lowest-cost fit
kept) is applied afterwards by summarise_pinn7.py; running the tries as separate processes does not change its outcome.
usage: python run_pinn7.py RHO SEED TRY CONF      CONF in causal100 (z-unit residual), causal100_fyscaled (force-unit residual)
ITERS / LBFGS environment variables shorten a smoke test."""
import sys, os, json, numpy as np
import pinn_soft as ps, pinn_causal as pc, og_exp_nn as ex
from og_nn import THETA_NOM
if __name__ == '__main__':
    rho = float(sys.argv[1]); seed = int(sys.argv[2]); k = int(sys.argv[3]); conf = sys.argv[4]
    ps.SIGN['v0'] = 1.6; pc.RATE_SCALE['fy'] = conf.endswith('fyscaled')
    iters = int(os.environ.get('ITERS', 20000)); lb = int(os.environ.get('LBFGS', 5000)); smoke = '_smoke' if iters < 20000 else ''
    r = pc.train_causal(rho, seed, iters=iters, lbfgs_iters=lb, w=(100, 100, 100, 1), causal=True, restart=k, tag='%s s%d try%d' % (conf, seed, k))
    p = r['p']; Yd = r['Yd']; sigS = ex.noise_sigma(ex.truth_data(THETA_NOM, r['A']))[ps.S5]
    Ysim = ps.sim_np(p, r['A'], ps.S5); cost = 0.5*float((((Ysim-Yd)/sigS[:, None])**2).sum()); floor = 0.5*Yd.size
    ev = ps.evaluate_sim(p, rho)
    rec = dict(method='pinn_'+conf+'_v0_1.6', v0=1.6, rho=rho, seed=seed, restart=k, lnFy_err=float(p[0]-THETA_NOM[3]), lnFy_err_adam=r['lnFy_err_adam'],
               cost=cost, cost_floor=floor, secs=r['secs'], t_adam=r['t_adam'], eps_final=r['eps_final'], w=p[1:].tolist(), hist=r['hist'], **ev)
    print('RESULT %s seed=%d try=%d: lnFy err %+.3f (after Adam %+.3f)  sim-cost/floor %.2f  heldout %.2e  x2amp %.2e  (%.0fs)' % (
        conf, seed, k, rec['lnFy_err'], rec['lnFy_err_adam'], cost/floor, ev['heldout'], ev['x2amp'], r['secs']), flush=True)
    json.dump(rec, open('results_softpinn/pinn7_%s_s%d_try%d%s.json' % (conf, seed, k, smoke), 'w'))
