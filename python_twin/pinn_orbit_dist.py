"""Round-4 review (iv): direct distance of trained soft-penalty PINNs to the scale orbit (F_y, z) -> (lambda F_y, z/lambda).
For each saved network (results_softpinn/*_net.pkl, rho = 2) the states (u, delta_j, z) are evaluated on the data grid of the
true simulation (dt_true, every 4th point) and compared with the true trajectory (pinn_truestates.true_states):
  e_u = ||u_net - u|| / ||u||,  e_d = ||delta_net - delta|| / ||delta||   (unchanged along the orbit)
  e_z(lambda) = ||lambda z_net - z|| / ||z||  at lambda_hat = F_y,net/F_y (the orbit point the network's F_y selects) and at the
  least-squares lambda* = <z_net, z>/<z_net, z_net>; per joint: correlation of z_net with z and the ratio lambda_j* / lambda_hat;
  e_f = ||F_y,net z_net - F_y z|| / ||F_y z||  (joint hysteretic force, invariant along the orbit).
Run from python_twin/:  python pinn_orbit_dist.py [pkl ...]  -> results_review/pinn_orbit_dist.json"""
import os, sys, glob, json, pickle
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import pinn_soft as ps
from og_nn import THETA_NOM
from pinn_truestates import true_states

def analyse(pk, ts):
    t, U, DJ, Z, Fy = ts; d = pickle.load(open(pk, 'rb')); sl = slice(None, None, 4)
    net = jax.tree_util.tree_map(jnp.asarray, d['tr']['net']); fr = jnp.asarray(d['freqs']); sc = (d['scales'][0], jnp.asarray(d['scales'][1]))
    tt = jnp.asarray(t[sl]); S = np.asarray(jax.vmap(lambda x: ps.states(net, fr, sc, x))(tt))
    u, dj, z = S[:, :ps.ND], S[:, ps.ND:ps.ND+ps.NJ], S[:, ps.ND+ps.NJ:]
    Ut, Dt, Zt = U[sl], DJ[sl], Z[sl]
    lam_hat = float(np.exp(float(d['tr']['lnFy'])-THETA_NOM[3])); lam_ls = float((z*Zt).sum()/(z*z).sum())
    nz = np.linalg.norm(Zt)
    rec = dict(file=os.path.basename(pk), law=d['law'], rho=d['rho'], seed=d['seed'], lnFy_err=float(d['tr']['lnFy'])-THETA_NOM[3],
               lam_hat=lam_hat, lam_ls=lam_ls, e_u=float(np.linalg.norm(u-Ut)/np.linalg.norm(Ut)), e_d=float(np.linalg.norm(dj-Dt)/np.linalg.norm(Dt)),
               e_z_lamhat=float(np.linalg.norm(lam_hat*z-Zt)/nz), e_z_lamls=float(np.linalg.norm(lam_ls*z-Zt)/nz), e_z_lam1=float(np.linalg.norm(z-Zt)/nz),
               e_force=float(np.linalg.norm(lam_hat*z-Zt)/nz), max_abs_z_net=float(np.abs(z).max()),
               corr_j=[float(np.corrcoef(z[:, j], Zt[:, j])[0, 1]) for j in range(Zt.shape[1])],
               lamj_over_lamhat=[float((z[:, j]@Zt[:, j])/(z[:, j]@z[:, j])/lam_hat) for j in range(Zt.shape[1])])
    return rec

if __name__ == '__main__':
    files = sys.argv[1:] or sorted(glob.glob('results_softpinn/pinn4_*_net.pkl'))
    files = [f for f in files if pickle.load(open(f, 'rb'))['rho'] == 2.0]
    ts = true_states(2.0); out = []
    for f in files:
        r = analyse(f, ts); out.append(r)
        print('%-48s law %s  lnFy err %+.3f  lam_hat %7.2f  lam* %7.2f | e_u %.3f  e_delta %.3f  e_z(lam_hat) %.3f  e_z(lam*) %.3f  e_z(1) %.3f | corr z_j %.3f-%.3f  lam_j*/lam_hat %.2f-%.2f' % (
            r['file'], r['law'], r['lnFy_err'], r['lam_hat'], r['lam_ls'], r['e_u'], r['e_d'], r['e_z_lamhat'], r['e_z_lamls'], r['e_z_lam1'],
            min(r['corr_j']), max(r['corr_j']), min(r['lamj_over_lamhat']), max(r['lamj_over_lamhat'])), flush=True)
    json.dump(out, open('results_review/pinn_orbit_dist.json', 'w'), indent=1)
