"""Soft-penalty PINN with ADAPTIVE LOSS BALANCING (added 2 Dec 2026 for the paper's PINN baseline).

Same physics, network, data, unknowns, collocation scheme, optimiser schedule and evaluation as pinn_causal.py
(causal weighting switched off); only the loss weights change during training.

Two published schemes are implemented (weights recomputed every `upd` Adam iterations from gradients with respect to
the NETWORK parameters only, then smoothed by a moving average, as in the original papers):
  'lra'      learning-rate annealing (Wang, Teng & Perdikaris 2021, SIAM J. Sci. Comput. 43:A3055):
             lambda_i_hat = max|grad L_eom| / mean|grad L_i|  for i in {compat, rate, data};  lambda_eom = 1
  'gradnorm' gradient-norm balancing (Wang et al. 2023, 'An expert's guide to training PINNs'):
             lambda_i_hat = (sum_j ||grad L_j||) / ||grad L_i||  for all four terms
Moving average: lambda <- alpha*lambda + (1-alpha)*lambda_hat, alpha = 0.9.
The weights are frozen at their final Adam values for the L-BFGS refinement.
"""
import time, numpy as np, scipy.optimize as so
import jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import pinn_soft as ps
import pinn_causal as pc
from pinn_soft import NW
import og_exp_nn as ex
from og_nn import THETA_NOM


def train_adaptive(rho, seed, scheme='lra', iters=20000, npb=64, w0_base=(1., 1., 1., 1.), upd=1000, alpha=0.9,
                   lr0=2e-3, lr1=1e-4, width=96, depth=3, lbfgs_iters=5000, npb_lbfgs=128, law='nn', log=2000, tag=''):
    ps.LAW['mode'] = law
    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A); sig_all = ex.noise_sigma(Yc)
    Yd = (Yc+sig_all[:, None]*rng.standard_normal(Yc.shape))[ps.S5]; dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35); w0 = rng.normal(0, 0.1, NW)
    sig = jnp.array(sig_all[ps.S5]); yd = jnp.array(Yd)
    tg, ag = ps.ag_interp(A); ag_d = jnp.interp(ps.TS, tg, ag)
    a_rms = float(np.sqrt(np.mean(Yd**2))); scales = (a_rms/(2*np.pi*5.0)**2, jnp.array(ps.Fy_nom/np.asarray(ps.KJj)))
    net, freqs = ps.init_net(jax.random.PRNGKey(seed), width, depth)
    P_fixed = jnp.array(w0)
    tr = dict(net=net, lnFy=jnp.array(THETA_NOM[3]+dFy))
    if law == 'nn': tr['P'] = jnp.array(w0)
    base = jnp.array(w0_base)

    def comps(tr, tc):
        P = tr['P'] if 'P' in tr else P_fixed
        e, c, r, d = pc.point_res(tr['net'], freqs, scales, P, tr['lnFy'], tc, jnp.interp(tc, tg, ag), yd, sig, ag_d)
        return jnp.stack([e.mean(), c.mean(), r.mean(), d.mean()])

    def loss(tr, tc, lam):
        L4 = comps(tr, tc)
        return jnp.sum(base*lam*L4), L4
    vg = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def comp_grad_stats(tr, tc):                      # per-term gradient statistics w.r.t. the network weights only
        def f(net):
            t2 = dict(tr); t2['net'] = net
            return comps(t2, tc)
        J = jax.jacrev(f)(tr['net'])
        flat = jnp.concatenate([jnp.reshape(x, (4, -1)) for x in jax.tree_util.tree_leaves(J)], axis=1)
        a = jnp.abs(flat)
        return a.max(1), a.mean(1), jnp.sqrt((flat**2).sum(1))
    gstats = jax.jit(comp_grad_stats)

    lam = jnp.ones(4); lam_hist = []
    m1 = jax.tree_util.tree_map(jnp.zeros_like, tr); m2 = jax.tree_util.tree_map(jnp.zeros_like, tr)
    b1, b2, epsA = 0.9, 0.999, 1e-8; key = jax.random.PRNGKey(10_000+seed); hist = []; t0 = time.time()
    for it in range(1, iters+1):
        key, k = jax.random.split(key); tc = pc.strat(k, npb)
        if it == 1 or it % upd == 0:
            gmax, gmean, gnorm = gstats(tr, tc)
            if scheme == 'lra':
                hat = jnp.concatenate([jnp.ones(1), gmax[0]/(base[1:]*gmean[1:]+1e-30)])
            elif scheme == 'gradnorm':
                hat = gnorm.sum()/(base*gnorm+1e-30)
            else:
                raise ValueError(scheme)
            lam = hat if it == 1 else alpha*lam+(1-alpha)*hat
            lam_hist.append(dict(it=it, lam=np.asarray(lam).tolist()))
        (L, L4), g = vg(tr, tc, lam)
        lr = lr0*(lr1/lr0)**(it/iters)
        m1 = jax.tree_util.tree_map(lambda m, gg: b1*m+(1-b1)*gg, m1, g); m2 = jax.tree_util.tree_map(lambda m, gg: b2*m+(1-b2)*gg*gg, m2, g)
        tr = jax.tree_util.tree_map(lambda p, m, v: p-lr*(m/(1-b1**it))/(jnp.sqrt(v/(1-b2**it))+epsA), tr, m1, m2)
        if it % log == 0 or it == 1:
            rec = dict(phase='adam', it=it, loss=float(L), eom=float(L4[0]), cmp=float(L4[1]), rate=float(L4[2]), data=float(L4[3]),
                       lam=np.asarray(lam).tolist(), lnFy_err=float(tr['lnFy']-THETA_NOM[3]), secs=time.time()-t0)
            hist.append(rec)
            print('%s adam %5d loss %.3e eom %.2e cmp %.2e rate %.2e data %.3f | lam %s | lnFy err %+.3f (%.0fs)' % (
                tag, it, rec['loss'], rec['eom'], rec['cmp'], rec['rate'], rec['data'],
                ' '.join('%.2g' % x for x in rec['lam']), rec['lnFy_err'], rec['secs']), flush=True)
    t_adam = time.time()-t0; lnFy_adam = float(tr['lnFy']-THETA_NOM[3])

    # ---- L-BFGS refinement on a fixed collocation set, weights frozen ----
    tcL = pc.strat(jax.random.PRNGKey(20_000+seed), npb_lbfgs)
    x0, unravel = ravel_pytree(tr); lamF = lam
    def fL(x):
        L4 = comps(unravel(x), tcL); return jnp.sum(base*lamF*L4), L4
    vgL = jax.jit(jax.value_and_grad(fL, has_aux=True))
    state = dict(n=0)
    def fun(x):
        (L, L4), g = vgL(jnp.array(x)); state['n'] += 1; state['aux'] = L4
        return float(L), np.asarray(g, dtype=np.float64)
    res = so.minimize(fun, np.asarray(x0, dtype=np.float64), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=lbfgs_iters, maxcor=50, ftol=1e-15, gtol=1e-12, maxfun=int(lbfgs_iters*1.3)))
    tr = unravel(jnp.array(res.x)); L4 = state['aux']
    rec = dict(phase='lbfgs', it=int(res.nit), loss=float(res.fun), eom=float(L4[0]), cmp=float(L4[1]), rate=float(L4[2]), data=float(L4[3]),
               lam=np.asarray(lamF).tolist(), lnFy_err=float(tr['lnFy']-THETA_NOM[3]), secs=time.time()-t0, msg=str(res.message))
    hist.append(rec)
    print('%s lbfgs %5d loss %.3e eom %.2e cmp %.2e rate %.2e data %.3f | lam frozen | lnFy err %+.3f (%.0fs) [%s]' % (
        tag, rec['it'], rec['loss'], rec['eom'], rec['cmp'], rec['rate'], rec['data'], rec['lnFy_err'], rec['secs'], rec['msg']), flush=True)
    P = tr['P'] if 'P' in tr else P_fixed
    p = np.r_[float(tr['lnFy']), np.array(P)]
    return dict(p=p, hist=hist, lam_hist=lam_hist, Yd=Yd, A=A, secs=time.time()-t0, t_adam=t_adam, lnFy_err_adam=lnFy_adam, law=law)
