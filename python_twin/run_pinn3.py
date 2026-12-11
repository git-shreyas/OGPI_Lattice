"""Run the adaptive-loss-balancing PINN (pinn_adaptive.py) and score it exactly as run_pinn2.py does.
usage: python run_pinn3.py RHO SEEDS ITERS LBFGS CONF TAG     e.g.  python run_pinn3.py 2.0 0 20000 5000 lra lra_s0
Also: CONF = causal100 re-runs the published causal configuration with the current library versions (reproducibility check)."""
import sys, json, numpy as np
import pinn_soft as ps, pinn_causal as pc, pinn_adaptive as pa, og_exp_nn as ex
from og_nn import THETA_NOM
CONF = {'lra':            dict(kind='adaptive', scheme='lra'),
        'gradnorm':       dict(kind='adaptive', scheme='gradnorm'),
        'lra_truelaw':    dict(kind='adaptive', scheme='lra', law='bw'),
        'causal100':      dict(kind='causal', w=(100, 100, 100, 1), causal=True)}
if __name__ == '__main__':
    rho = float(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(',')]; iters = int(sys.argv[3]); lb = int(sys.argv[4]); conf = sys.argv[5]; tag = sys.argv[6]
    c = dict(CONF[conf]); kind = c.pop('kind'); res = []
    for seed in seeds:
        if kind == 'adaptive':
            r = pa.train_adaptive(rho, seed, iters=iters, lbfgs_iters=lb, tag='%s s%d' % (conf, seed), **c)
        else:
            r = pc.train_causal(rho, seed, iters=iters, lbfgs_iters=lb, tag='%s s%d' % (conf, seed), **c)
        p = r['p']; Yd = r['Yd']; sigS = ex.noise_sigma(ex.truth_data(THETA_NOM, r['A']))[ps.S5]
        Ysim = ps.sim_np(p, r['A'], ps.S5); cost = 0.5*float((((Ysim-Yd)/sigS[:, None])**2).sum()); floor = 0.5*Yd.size
        ev = ps.evaluate_sim(p, rho)
        rec = dict(method='pinn_'+conf, rho=rho, seed=seed, lnFy_err=float(p[0]-THETA_NOM[3]), lnFy_err_adam=r['lnFy_err_adam'], cost=cost, cost_floor=floor,
                   secs=r['secs'], t_adam=r['t_adam'], w=p[1:].tolist(), hist=r['hist'], lam_hist=r.get('lam_hist'), **ev)
        res.append(rec)
        print('RESULT rho=%.1f seed=%d %s: lnFy err %+.3f (after Adam %+.3f)  sim-cost/floor %.2f  heldout %.2e  x2amp %.2e  (%.0fs)' % (
            rho, seed, conf, rec['lnFy_err'], rec['lnFy_err_adam'], cost/floor, ev['heldout'], ev['x2amp'], r['secs']), flush=True)
        json.dump(res, open('results_softpinn/pinn3_%s.json' % tag, 'w'))
