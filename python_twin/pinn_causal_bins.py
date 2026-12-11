"""Round-3 review: which causal bins carried weight at the end of training, and how far the true joints are activated there.
For each saved network: per-bin loss L_b (physics weight 100, data 1, as trained), causal weights exp(-eps*cumsum L_b),
and, from the true trajectory, the peak |z| over the eight joints in each bin."""
import os, sys, json, pickle, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import pinn_soft as ps, pinn_causal as pc, og_exp_nn as ex, pinn_diag_net as dn
from og_nn import THETA_NOM
S5 = ps.S5
RUNS = [('pinn4_truelaw_eps0.1_rho2_s0_net.pkl', 0.1), ('pinn4_truelaw_eps1_rho2_s0_net.pkl', 1.0), ('pinn4_truelaw_rho2_a_s0_net.pkl', 0.01)]
out = []
zt = None
for fn, eps in RUNS:
    d = pickle.load(open('results_softpinn/' + fn, 'rb')); tr = d['tr']; seed = d['seed']; A = d['A']
    ps.LAW['mode'] = d['law']; pc.RATE_SCALE['fy'] = False
    rng = np.random.default_rng(1000+seed); Yc = ex.truth_data(THETA_NOM, A); sig_all = ex.noise_sigma(Yc)
    Yd = (Yc+sig_all[:, None]*rng.standard_normal(Yc.shape))[S5]; sig = jnp.array(sig_all[S5]); yd = jnp.array(Yd)
    tg, ag = ps.ag_interp(A); ag_d = jnp.interp(pc.TS, tg, ag)
    net = jax.tree_util.tree_map(jnp.array, tr['net']); freqs = jnp.array(d['freqs']); scales = (d['scales'][0], jnp.array(d['scales'][1]))
    P = jnp.zeros(ps.NW); tc = pc.strat(jax.random.PRNGKey(20_000+seed), 128)
    e, c, r, dd = pc.point_res(net, freqs, scales, P, jnp.array(tr['lnFy']), tc, jnp.interp(tc, tg, ag), yd, sig, ag_d)
    W = jnp.array([100., 100., 100., 1.])
    Lb = np.asarray((W[0]*e+W[1]*c+W[2]*r).reshape(pc.NBIN, -1).mean(1)+W[3]*(pc.DBIN@dd))
    cum = np.concatenate([[0.0], np.cumsum(Lb)[:-1]]); w = np.exp(-eps*cum)
    databin = np.asarray(pc.DBIN@dd)
    if zt is None:
        t, Nt, Zt, Ej = dn.truth_states(A); tb = np.clip(np.floor(t/ps.T*pc.NBIN).astype(int), 0, pc.NBIN-1)
        zt = np.array([np.abs(Zt[tb == b]).max() for b in range(pc.NBIN)])
    nact = int((w > 0.01).sum())
    rec = dict(net=fn, eps=eps, weights=w.tolist(), bin_loss=Lb.tolist(), bin_data=databin.tolist(), z_true_peak=zt.tolist(), n_bins_w_gt_0p01=nact,
               last_bin_w_gt_0p01=int(np.where(w > 0.01)[0].max()), t_end_trained=float((np.where(w > 0.01)[0].max()+1)*ps.T/pc.NBIN))
    out.append(rec)
    print('%s eps=%g: bins with w>0.01: %d (up to t=%.3f s); data loss per bin first 8: %s' % (fn, eps, nact, rec['t_end_trained'], ' '.join('%.2g' % x for x in databin[:8])), flush=True)
print('true peak |z| per bin:', ' '.join('%.2f' % x for x in zt))
json.dump(out, open('results_review/pinn_causal_bins.json', 'w'))
