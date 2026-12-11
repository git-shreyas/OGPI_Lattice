"""Review revision (4 Dec 2026): extra seeds / activation level for the decisive soft-penalty PINN ablations, saving the
trained network so that the equation-of-motion residual can be analysed along the PINN trajectory (pinn_diag.py).
usage: python run_pinn4.py RHO SEEDS CONF TAG     CONF in causal100, causal100_truelaw"""
import sys, json, pickle, numpy as np, jax
import pinn_soft as ps, pinn_causal as pc, og_exp_nn as ex
from og_nn import THETA_NOM
CONF = {'causal100': dict(w=(100, 100, 100, 1), causal=True),
        'causal100_truelaw': dict(w=(100, 100, 100, 1), causal=True, law='bw'),
        'causal100_fyscaled': dict(w=(100, 100, 100, 1), causal=True),
        'causal100_truelaw_fyscaled': dict(w=(100, 100, 100, 1), causal=True, law='bw'),
        # round-2 review: stricter causality, epsilon held fixed (no schedule)
        'causal100_truelaw_eps0.1': dict(w=(100, 100, 100, 1), causal=True, law='bw', eps_list=(0.1,)),
        'causal100_truelaw_eps1': dict(w=(100, 100, 100, 1), causal=True, law='bw', eps_list=(1.0,)),
        # round-3 review: force-unit closure with other physics weights; true law with data weight halved / doubled
        'causal10_fyscaled': dict(w=(10, 10, 10, 1), causal=True),
        'causal1000_fyscaled': dict(w=(1000, 1000, 1000, 1), causal=True),
        'causal100_truelaw_data0.5_fyscaled': dict(w=(100, 100, 100, 0.5), causal=True, law='bw'),
        'causal100_truelaw_data2_fyscaled': dict(w=(100, 100, 100, 2), causal=True, law='bw')}
if __name__ == '__main__':
    pc.RATE_SCALE['fy'] = sys.argv[3].endswith('fyscaled')
    rho = float(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(',')]; conf = sys.argv[3]; tag = sys.argv[4]; res = []
    for seed in seeds:
        r = pc.train_causal(rho, seed, iters=20000, lbfgs_iters=5000, tag='%s rho%.0f s%d' % (conf, rho, seed), **CONF[conf])
        p = r['p']; Yd = r['Yd']; sigS = ex.noise_sigma(ex.truth_data(THETA_NOM, r['A']))[ps.S5]
        Ysim = ps.sim_np(p, r['A'], ps.S5); cost = 0.5*float((((Ysim-Yd)/sigS[:, None])**2).sum()); floor = 0.5*Yd.size
        ev = ps.evaluate_sim(p, rho)
        rec = dict(method='pinn_'+conf, rho=rho, seed=seed, lnFy_err=float(p[0]-THETA_NOM[3]), lnFy_err_adam=r['lnFy_err_adam'], cost=cost,
                   cost_floor=floor, secs=r['secs'], t_adam=r['t_adam'], eps_final=r['eps_final'], w=p[1:].tolist(), hist=r['hist'], **ev)
        res.append(rec)
        pickle.dump(dict(tr=jax.tree_util.tree_map(np.asarray, r['tr']), freqs=np.asarray(r['freqs']),
                         scales=(float(r['scales'][0]), np.asarray(r['scales'][1])), A=r['A'], rho=rho, seed=seed, law=r['law']),
                    open('results_softpinn/pinn4_%s_s%d_net.pkl' % (tag, seed), 'wb'))
        print('RESULT rho=%.1f seed=%d %s: lnFy err %+.3f (after Adam %+.3f)  sim-cost/floor %.2f  heldout %.2e  x2amp %.2e  (%.0fs)' % (
            rho, seed, conf, rec['lnFy_err'], rec['lnFy_err_adam'], cost/floor, ev['heldout'], ev['x2amp'], r['secs']), flush=True)
        json.dump(res, open('results_softpinn/pinn4_%s.json' % tag, 'w'))
