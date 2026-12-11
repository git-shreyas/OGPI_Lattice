"""Round-4 review (i): soft-penalty PINN warm-started at the truth.
Configuration of the true-law z-unit runs (causal100_truelaw: weights 100/100/100/1, causal training, true Bouc-Wen law,
rate residual in units of z), rho = 2, seed 0 (same data as the cold-start run pinn4_truelaw_rho2_a, seed 0).
Warm start: the network is first fitted, by least squares on the states alone (no physics, no data), to the true trajectory
(u, delta_j, z on the dt_true grid, scaled by the output scales of the network), with the same initialisation and architecture;
ln F_y starts at the truth.
Then either
  'adam':  the usual schedule (Adam 20 000 iterations, learning rate 2e-3 -> 1e-4, then L-BFGS 5000), or
  'lbfgs': L-BFGS (5000) only, no Adam,
and the run reports whether ln F_y stays at the truth. The trained network is saved and its distance to the orbit computed
(pinn_orbit_dist.analyse).
Run from python_twin/:  python pinn_warm.py MODE   -> results_softpinn/pinn_warm_MODE.json, _net.pkl"""
import os, sys, json, time, pickle
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import pinn_soft as ps, pinn_causal as pc, og_exp_nn as ex
from og_nn import THETA_NOM
from pinn_truestates import true_states
from pinn_orbit_dist import analyse
MODE = sys.argv[1]; RHO = 2.0; SEED = 0; NPRE = int(sys.argv[2]) if len(sys.argv) > 2 else 30000

def pretrain(ts):
    t, U, DJ, Z, Fy = ts
    rng = np.random.default_rng(1000+SEED); A = ex.amplitude(RHO); Yc = ex.truth_data(THETA_NOM, A); sig_all = ex.noise_sigma(Yc)
    Yd = (Yc+sig_all[:, None]*rng.standard_normal(Yc.shape))[ps.S5]          # same data, hence same output scales as the run
    us = float(np.sqrt(np.mean(Yd**2)))/(2*np.pi*5.0)**2; dys = jnp.array(ps.Fy_nom/np.asarray(ps.KJj)); scales = (us, dys)
    net, freqs = ps.init_net(jax.random.PRNGKey(SEED), 96, 3)
    T_ = jnp.asarray(t); Ut, Dt, Zt = jnp.asarray(U), jnp.asarray(DJ), jnp.asarray(Z)
    def loss(net, idx):
        S = jax.vmap(lambda x: ps.states(net, freqs, scales, x))(T_[idx])
        return (jnp.mean(((S[:, :ps.ND]-Ut[idx])/us)**2)+jnp.mean(((S[:, ps.ND:ps.ND+ps.NJ]-Dt[idx])/dys)**2)
                + jnp.mean((S[:, ps.ND+ps.NJ:]-Zt[idx])**2))
    vg = jax.jit(jax.value_and_grad(loss)); m1 = jax.tree_util.tree_map(jnp.zeros_like, net); m2 = jax.tree_util.tree_map(jnp.zeros_like, net)
    key = jax.random.PRNGKey(77); t0 = time.time()
    for it in range(1, NPRE+1):
        key, k = jax.random.split(key); idx = jax.random.randint(k, (2048,), 0, len(t))
        L, g = vg(net, idx); lr = 2e-3*(1e-5/2e-3)**(it/NPRE)
        m1 = jax.tree_util.tree_map(lambda m, gg: 0.9*m+0.1*gg, m1, g); m2 = jax.tree_util.tree_map(lambda m, gg: 0.999*m+0.001*gg*gg, m2, g)
        net = jax.tree_util.tree_map(lambda p, m, v: p-lr*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it))+1e-8), net, m1, m2)
        if it % 5000 == 0: print('pretrain %6d  loss %.3e  (%.0fs)' % (it, float(L), time.time()-t0), flush=True)
    return net, freqs, scales

if __name__ == '__main__':
    t0 = time.time(); ts = true_states(RHO)
    net, freqs, scales = pretrain(ts)
    pk0 = 'results_softpinn/pinn_warm_pretrained_net.pkl'
    pickle.dump(dict(tr=dict(net=jax.tree_util.tree_map(np.asarray, net), lnFy=np.asarray(THETA_NOM[3])), freqs=np.asarray(freqs),
                     scales=(float(scales[0]), np.asarray(scales[1])), A=ex.amplitude(RHO), rho=RHO, seed=SEED, law='bw'), open(pk0, 'wb'))
    d0 = analyse(pk0, ts)
    print('pretrained: e_u %.4f  e_delta %.4f  e_z %.4f' % (d0['e_u'], d0['e_d'], d0['e_z_lam1']), flush=True)
    pc.RATE_SCALE['fy'] = False
    iters = 20000 if MODE == 'adam' else 0
    r = pc.train_causal(RHO, SEED, iters=iters, lbfgs_iters=5000, w=(100, 100, 100, 1), causal=True, law='bw', log=1000,
                        tag='warm-%s' % MODE, net0=net, lnFy0=THETA_NOM[3])
    p = r['p']; Yd = r['Yd']; sigS = ex.noise_sigma(ex.truth_data(THETA_NOM, r['A']))[ps.S5]
    Ysim = ps.sim_np(p, r['A'], ps.S5); cost = 0.5*float((((Ysim-Yd)/sigS[:, None])**2).sum()); floor = 0.5*Yd.size
    ev = ps.evaluate_sim(p, RHO)
    pk = 'results_softpinn/pinn_warm_%s_net.pkl' % MODE
    pickle.dump(dict(tr=jax.tree_util.tree_map(np.asarray, r['tr']), freqs=np.asarray(r['freqs']), scales=(float(r['scales'][0]), np.asarray(r['scales'][1])),
                     A=r['A'], rho=RHO, seed=SEED, law='bw'), open(pk, 'wb'))
    d1 = analyse(pk, ts)
    rec = dict(mode=MODE, rho=RHO, seed=SEED, lnFy_err=float(p[0]-THETA_NOM[3]), lnFy_err_adam=r['lnFy_err_adam'], cost_floor_ratio=cost/floor,
               hist=r['hist'], pretrained=d0, final=d1, secs=time.time()-t0, **ev)
    json.dump(rec, open('results_softpinn/pinn_warm_%s.json' % MODE, 'w'), indent=1)
    print('RESULT warm-%s: lnFy err %+.4f (after Adam %+.4f)  sim-cost/floor %.2f  heldout %.2e | final e_u %.3f e_delta %.3f e_z(lam_hat) %.3f lam_hat %.2f  (%.0f min)' % (
        MODE, rec['lnFy_err'], rec['lnFy_err_adam'], cost/floor, ev['heldout'], d1['e_u'], d1['e_d'], d1['e_z_lamhat'], d1['lam_hat'], rec['secs']/60), flush=True)
