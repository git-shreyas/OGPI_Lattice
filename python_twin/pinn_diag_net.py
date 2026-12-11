"""Review revision (M1): analyse a trained soft-penalty PINN along its own trajectory.
For each saved network: max|z|, member forces of the slip-prone braces against the true ones, the rate-law residual in the
units used by the penalty (z units) and relative to the size of dz/dt, the joint dissipation implied by the PINN's
(F_y, z, delta_j), and the work done by the equation-of-motion residual.  usage: python pinn_diag_net.py NET.pkl [...]"""
import os, sys, json, pickle, numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import pinn_soft as ps, og_exp_nn as ex
from og_nn import *
m = ex._M; J = np.where(m['isj'] == 1)[0]

def truth_states(A, law=np.array([2.0]), dt=0.0005):
    """True trajectory on a 0.5 ms grid: brace forces, z, joint slip, joint dissipation."""
    kb, kj, Fy, xi = params_from_theta(m, THETA_NOM)
    K0 = init_tangent(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, m['ndof']); C, _ = rayleigh(K0, m['M'], xi)
    T = ex.CFG['T']; ns = int(round(T/dt)); t = np.arange(ns+1)*dt; ag = excitation(t, A); n = m['ndof']; nb = m['nb']; M = m['M']; r = m['r']
    u = np.zeros(n); v = np.zeros(n); dj = np.zeros(nb); z = np.zeros(nb); dl = np.zeros(nb)
    f0, *_ = assemble(u, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, False); a = (-M*r*ag[0]-C@v-f0)/M
    NB = np.zeros((ns+1, nb)); Z = np.zeros((ns+1, nb)); Ej = 0.0
    for s in range(ns):
        un, vn, an = u.copy(), v.copy(), a.copy(); p = -M*r*ag[s+1]; uc = u.copy()
        for it in range(40):
            acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
            f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, True)
            du = np.linalg.solve(K+(2/dt)*C+np.diag((4/dt**2)*M), -(M*acc+C@vel+f-p)); uc = uc+du
            if np.linalg.norm(du) < 1e-13+1e-10*np.linalg.norm(uc) and it > 0: break
        acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
        f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, True)
        Ej += np.sum(((1-ALPHA)*Fy*0.5*(zc+z)*(djc-dj))[J]) - np.sum((0.5*(1-ALPHA)*Fy*(Fy/kj)*(zc**2-z**2))[J])
        u, v, a, dj, z, dl = uc, vel, acc, djc, zc, dlc; NB[s+1] = Nb; Z[s+1] = z
    return t, NB[:, J], Z[:, J], Ej

def analyse(path):
    d = pickle.load(open(path, 'rb')); tr = d['tr']; freqs = jnp.array(d['freqs']); scales = (d['scales'][0], jnp.array(d['scales'][1]))
    net = jax.tree_util.tree_map(jnp.array, tr['net']); lnFy = float(tr['lnFy']); Fy = np.exp(lnFy)
    ps.LAW['mode'] = d['law']; P = jnp.array(tr['P']) if 'P' in tr else jnp.zeros(ps.NW)
    t, Ntrue, Ztrue, Ej_true = truth_states(d['A'])
    tt = jnp.array(t)
    f = lambda s: ps.states(net, freqs, scales, s); f1 = ps.d1(f); f2 = ps.d1(f1)
    S = np.asarray(jax.vmap(f)(tt)); S1 = np.asarray(jax.vmap(f1)(tt)); S2 = np.asarray(jax.vmap(f2)(tt))
    ND, NJ = ps.ND, ps.NJ
    u = S[:, :ND]; vel = S1[:, :ND]; acc = S2[:, :ND]; dj = S[:, ND:ND+NJ]; djd = S1[:, ND:ND+NJ]; z = S[:, ND+NJ:]; zd = S1[:, ND+NJ:]
    el = np.asarray(jax.vmap(ps.elong)(jnp.array(u))); KB = np.asarray(ps.KBj); KJ = np.asarray(ps.KJj); I = np.asarray(ps.ISJj)
    Nj = KB[I]*(el[:, I]-dj)                                     # PINN brace forces
    dy = Fy/KJ; s = djd/np.sqrt(djd**2+(0.05*dy)**2)
    h = np.asarray(ps.hclos_v(P, jnp.array(z), jnp.array(s)))
    rz = zd-djd/dy*h                                             # rate-law residual in z units (what the penalty sees, /30)
    Jel = np.asarray(jax.vmap(jax.jacfwd(ps.elong))(jnp.array(u))); N = KB*el; N[:, I] = Nj
    force = np.einsum('nbd,nb->nd', Jel, N)
    ag = np.interp(t, np.asarray(ps.ag_interp(d['A'])[0]), np.asarray(ps.ag_interp(d['A'])[1]))
    reom = ps.Mdiag*acc+vel@np.asarray(ps.Cdamp).T+force+ps.Mdiag*ps.R_inf*ag[:, None]   # physical EOM residual (N)
    dt = t[1]-t[0]
    Wr = float(np.sum(0.5*((reom*vel)[1:]+(reom*vel)[:-1]))*dt)
    Ej_pinn = float(np.sum(0.5*((1-ALPHA)*Fy*z[1:]+(1-ALPHA)*Fy*z[:-1])*(dj[1:]-dj[:-1])) - np.sum(0.5*(1-ALPHA)*Fy*dy*(z[-1]**2-z[0]**2)))
    return dict(net=os.path.basename(path), law=d['law'], rho=d['rho'], seed=d['seed'], lnFy_err=lnFy-THETA_NOM[3],
                max_abs_z=float(np.abs(z).max()), max_abs_z_true=float(np.abs(Ztrue).max()),
                hyst_force_rms_pinn=float(np.sqrt(np.mean(((1-ALPHA)*Fy*z)**2))), hyst_force_rms_true=float(np.sqrt(np.mean(((1-ALPHA)*np.exp(THETA_NOM[3])*Ztrue)**2))),
                brace_force_relerr=float(np.linalg.norm(Nj-Ntrue)/np.linalg.norm(Ntrue)),
                rate_res_rms_z=float(np.sqrt(np.mean(rz**2))), zdot_rms=float(np.sqrt(np.mean(zd**2))),
                rate_res_rel=float(np.sqrt(np.mean(rz**2))/np.sqrt(np.mean(zd**2))),
                rate_res_rms_force=float(np.sqrt(np.mean(((1-ALPHA)*Fy*rz)**2))),
                eom_res_rms_N=float(np.sqrt(np.mean(reom**2))), work_eom_residual=Wr, E_joint_pinn=Ej_pinn, E_joint_true=float(Ej_true))
if __name__ == '__main__':
    out = []
    for p in sys.argv[1:]:
        r = analyse(p); out.append(r); print(json.dumps(r), flush=True)
    json.dump(out, open('results_review/pinn_diag_net.json', 'w'), indent=1)
