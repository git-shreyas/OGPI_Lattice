"""True trajectory of the lattice (Bouc-Wen n=2, data time step dt_true): displacements u, joint slips delta_j and hysteretic
variables z of the eight joints, as in b1_orbit.joint_states but also returning u. Used by pinn_orbit_dist.py and pinn_warm.py."""
import numpy as np
import og_exp_nn as ex
from og_nn import *
m = ex._M
LAW = np.array([2.0])

def true_states(rho):
    A = ex.amplitude(rho); dt = ex.CFG['dt_true']; T = ex.CFG['T']
    kb, kj, Fy, xi = params_from_theta(m, THETA_NOM)
    K0 = init_tangent(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, m['ndof'])
    C, _ = rayleigh(K0, m['M'], xi)
    ns = int(round(T/dt)); t = np.arange(ns+1)*dt; ag = excitation(t, A)
    n = m['ndof']; nb = m['nb']; M = m['M']; r = m['r']
    u = np.zeros(n); v = np.zeros(n); dj = np.zeros(nb); z = np.zeros(nb); dl = np.zeros(nb)
    f0, _, _, _, _, _ = assemble(u, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, dj, z, dl, False)
    a = (-M*r*ag[0]-C@v-f0)/M
    U = np.zeros((ns+1, n)); DJ = np.zeros((ns+1, nb)); Z = np.zeros((ns+1, nb))
    for step in range(ns):
        un, vn, an = u.copy(), v.copy(), a.copy(); p = -M*r*ag[step+1]; uc = u.copy()
        for it in range(40):
            acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
            f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, dj, z, dl, True)
            R = M*acc+C@vel+f-p; Keff = K+(2/dt)*C+np.diag((4/dt**2)*M); du = np.linalg.solve(Keff, -R); uc = uc+du
            if np.linalg.norm(du) < 1e-13+1e-10*np.linalg.norm(uc) and it > 0: break
        acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
        f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, dj, z, dl, True)
        u, v, a, dj, z, dl = uc, vel, acc, djc, zc, dlc
        U[step+1] = u; DJ[step+1] = dj; Z[step+1] = z
    J = np.where(m['isj'] == 1)[0]
    return t, U, DJ[:, J], Z[:, J], Fy
