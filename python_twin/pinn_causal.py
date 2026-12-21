"""Soft-penalty PINN with causal training (Wang, Sankaran & Perdikaris causal weighting) and L-BFGS refinement.
Same physics, network, data, unknowns and evaluation as pinn_soft.py; only the training procedure differs."""
import time, numpy as np, scipy.optimize as so
import jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import pinn_soft as ps
from pinn_soft import ND, NJ, S5, T, TS, WF, Mj, Cj, Rj, KBj, KJj, ISJj, ALPHA_, Fy_nom, NW
import og_exp_nn as ex
from og_nn import THETA_NOM

RATE_SCALE = {'fy': False}
NBIN = 32
TB = np.clip(np.floor(np.asarray(TS)/T*NBIN).astype(int), 0, NBIN-1)
DBIN = np.zeros((NBIN, len(TB)))
for k, b in enumerate(TB): DBIN[b, k] = 1.0
DBIN = jnp.array(DBIN/DBIN.sum(1, keepdims=True))          # per-bin mean of the data residual

def point_res(net, freqs, scales, P, lnFy, tc, ag_c, yd, sig, ag_d):
    Fy = jnp.exp(lnFy)
    f = lambda t: ps.states(net, freqs, scales, t)
    f1 = ps.d1(f); f2 = ps.d1(f1)
    S_ = jax.vmap(f)(tc); S1 = jax.vmap(f1)(tc); S2 = jax.vmap(f2)(tc)
    u = S_[:, :ND]; v = S1[:, :ND]; a = S2[:, :ND]; dj = S_[:, ND:ND+NJ]; djd = S1[:, ND:ND+NJ]; z = S_[:, ND+NJ:]; zd = S1[:, ND+NJ:]
    el = jax.vmap(ps.elong)(u); Jel = jax.vmap(jax.jacfwd(ps.elong))(u)
    N = KBj*el
    N = N.at[:, ISJj].set(KBj[ISJj]*(el[:, ISJj]-dj))
    force = jnp.einsum('nbd,nb->nd', Jel, N)
    e = (Mj*a+v@Cj.T+force+Mj*Rj*ag_c[:, None])/(Mj*0.5*jnp.sqrt(jnp.mean(yd**2)))
    c = (KBj[ISJj]*(el[:, ISJj]-dj)-ALPHA_*KJj*dj-(1.0-ALPHA_)*Fy*z)/Fy_nom
    dy = Fy/KJj; v0 = ps.SIGN['v0']*dy; s = djd/jnp.sqrt(djd**2+v0**2)
    r = (zd-djd/dy*ps.hclos_v(P, z, s))/30.0
    if RATE_SCALE['fy']: r = r*(Fy/Fy_nom)          # review revision: rate-law residual in force units (does not vanish as F_y grows)
    fd = jax.vmap(f2)(TS)[:, :ND]; S5j = jnp.array(S5); ya = (fd[:, S5j]+ag_d[:, None]*Rj[S5j]).T
    dres = ((ya@WF.T)-yd)/sig[:, None]
    return jnp.mean(e**2, 1), jnp.mean(c**2, 1), jnp.mean(r**2, 1), jnp.mean(dres**2, 0)

def strat(key, npb):
    u = jax.random.uniform(key, (NBIN, npb))
    return ((jnp.arange(NBIN)[:, None]+u)/NBIN*T).ravel()

def train_causal(rho, seed, iters=20000, npb=64, w=(1., 1., 1., 1.), causal=True, eps_list=(0.01, 0.1, 1.0, 10.0),
                 lr0=2e-3, lr1=1e-4, width=96, depth=3, lbfgs_iters=5000, npb_lbfgs=128, law='nn', log=2000, tag='', net0=None, lnFy0=None, restart=0):
    # net0, lnFy0 (round-4 review, warm-start test): initial network parameters and ln F_y; None = the usual random start
    ps.LAW['mode'] = law
    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A); sig_all = ex.noise_sigma(Yc)
    Yd = (Yc+sig_all[:, None]*rng.standard_normal(Yc.shape))[S5]; dFy = rng.choice([-1, 1])*rng.uniform(0.15, 0.35); w0 = rng.normal(0, 0.1, NW)
    if restart:          # restart k of the closure's rule (run_closure_more.py): same data, new slip-load start, weights and network
        r2 = np.random.default_rng(7000+100*seed+restart); dFy = r2.choice([-1, 1])*r2.uniform(0.15, 0.35); w0 = r2.normal(0, 0.1, NW)
    sig = jnp.array(sig_all[S5]); yd = jnp.array(Yd)
    tg, ag = ps.ag_interp(A); ag_d = jnp.interp(TS, tg, ag)
    a_rms = float(np.sqrt(np.mean(Yd**2))); scales = (a_rms/(2*np.pi*5.0)**2, jnp.array(Fy_nom/np.asarray(KJj)))
    net, freqs = ps.init_net(jax.random.PRNGKey(seed+1000*restart), width, depth)
    P_fixed = jnp.array(w0)
    if net0 is not None: net = net0
    tr = dict(net=net, lnFy=jnp.array(THETA_NOM[3]+dFy if lnFy0 is None else lnFy0))
    if law == 'nn': tr['P'] = jnp.array(w0)
    W = jnp.array(w)

    def bin_losses(tr, tc):
        P = tr['P'] if 'P' in tr else P_fixed
        e, c, r, d = point_res(tr['net'], freqs, scales, P, tr['lnFy'], tc, jnp.interp(tc, tg, ag), yd, sig, ag_d)
        phys = (W[0]*e+W[1]*c+W[2]*r).reshape(NBIN, -1).mean(1)
        Lb = phys+W[3]*(DBIN@d)
        return Lb, (e.mean(), c.mean(), r.mean(), d.mean())

    def adam_loss(tr, tc, eps):
        Lb, aux = bin_losses(tr, tc)
        if causal:
            cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(jax.lax.stop_gradient(Lb))[:-1]])
            cw = jnp.exp(-eps*cum)
        else:
            cw = jnp.ones(NBIN)
        return jnp.mean(cw*Lb), (aux, cw.min())
    vg = jax.jit(jax.value_and_grad(adam_loss, has_aux=True))

    m1 = jax.tree_util.tree_map(jnp.zeros_like, tr); m2 = jax.tree_util.tree_map(jnp.zeros_like, tr)
    b1, b2, epsA = 0.9, 0.999, 1e-8; key = jax.random.PRNGKey(10_000+seed+1000*restart); hist = []; t0 = time.time(); ke = 0
    for it in range(1, iters+1):
        key, k = jax.random.split(key); tc = strat(k, npb)
        (L, (aux, cwmin)), g = vg(tr, tc, eps_list[ke])
        if causal and it % 100 == 0 and float(cwmin) > 0.99 and ke < len(eps_list)-1: ke += 1
        lr = lr0*(lr1/lr0)**(it/iters)
        m1 = jax.tree_util.tree_map(lambda m, gg: b1*m+(1-b1)*gg, m1, g); m2 = jax.tree_util.tree_map(lambda m, gg: b2*m+(1-b2)*gg*gg, m2, g)
        tr = jax.tree_util.tree_map(lambda p, m, v: p-lr*(m/(1-b1**it))/(jnp.sqrt(v/(1-b2**it))+epsA), tr, m1, m2)
        if it % log == 0 or it == 1:
            rec = dict(phase='adam', it=it, loss=float(L), eom=float(aux[0]), cmp=float(aux[1]), rate=float(aux[2]), data=float(aux[3]),
                       eps=float(eps_list[ke]) if causal else 0.0, cwmin=float(cwmin), lnFy_err=float(tr['lnFy']-THETA_NOM[3]), secs=time.time()-t0)
            hist.append(rec)
            print('%s adam %5d loss %.3e eom %.2e cmp %.2e rate %.2e data %.3f | eps %.2g min-w %.3f | lnFy err %+.3f (%.0fs)' % (
                tag, it, rec['loss'], rec['eom'], rec['cmp'], rec['rate'], rec['data'], rec['eps'], rec['cwmin'], rec['lnFy_err'], rec['secs']), flush=True)
    t_adam = time.time()-t0; lnFy_adam = float(tr['lnFy']-THETA_NOM[3])

    # ---- L-BFGS refinement: fixed collocation set, causal weights frozen at their current values ----
    tcL = strat(jax.random.PRNGKey(20_000+seed), npb_lbfgs)
    Lb0, _ = bin_losses(tr, tcL)
    if causal:
        cum = np.concatenate([[0.0], np.cumsum(np.asarray(Lb0))[:-1]]); cwF = jnp.array(np.exp(-eps_list[ke]*cum))
    else:
        cwF = jnp.ones(NBIN)
    x0, unravel = ravel_pytree(tr)
    def fL(x):
        Lb, aux = bin_losses(unravel(x), tcL); return jnp.mean(cwF*Lb), aux
    vgL = jax.jit(jax.value_and_grad(fL, has_aux=True))
    state = dict(n=0, t=time.time())
    def fun(x):
        (L, aux), g = vgL(jnp.array(x)); state['n'] += 1; state['aux'] = aux; state['L'] = float(L)
        return float(L), np.asarray(g, dtype=np.float64)
    def cb(xk):
        if state['n'] % 250 < 2 or True:
            pass
    res = so.minimize(fun, np.asarray(x0, dtype=np.float64), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=lbfgs_iters, maxcor=50, ftol=1e-15, gtol=1e-12, maxfun=int(lbfgs_iters*1.3)))
    tr = unravel(jnp.array(res.x)); aux = state['aux']
    rec = dict(phase='lbfgs', it=int(res.nit), loss=float(res.fun), eom=float(aux[0]), cmp=float(aux[1]), rate=float(aux[2]), data=float(aux[3]),
               eps=float(eps_list[ke]) if causal else 0.0, cwmin=float(cwF.min()), lnFy_err=float(tr['lnFy']-THETA_NOM[3]), secs=time.time()-t0,
               msg=str(res.message))
    hist.append(rec)
    print('%s lbfgs %5d loss %.3e eom %.2e cmp %.2e rate %.2e data %.3f | frozen min-w %.3f | lnFy err %+.3f (%.0fs) [%s]' % (
        tag, rec['it'], rec['loss'], rec['eom'], rec['cmp'], rec['rate'], rec['data'], rec['cwmin'], rec['lnFy_err'], rec['secs'], rec['msg']), flush=True)
    P = tr['P'] if 'P' in tr else P_fixed
    p = np.r_[float(tr['lnFy']), np.array(P)]
    return dict(p=p, hist=hist, Yd=Yd, A=A, secs=time.time()-t0, t_adam=t_adam, lnFy_err_adam=lnFy_adam, eps_final=float(eps_list[ke]), law=law, tr=tr, freqs=freqs, scales=scales)
