"""Review revision (M1): size of the joint-induced force along the TRUE trajectory, in the units of the PINN's
equation-of-motion residual. If a PINN replaced the hysteretic joints by elastic ones (F_y -> inf) and kept the true
trajectory, its EOM residual would be r = f_true(u,q) - f_el(u); scaled as in pinn_soft (by M * 0.5 * rms of the measured
accelerations) its mean square is directly comparable with the 'eom' values of Table 4. Also reports the joint
dissipation and input energy of the true response."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import json, sys, numpy as np
import og_exp_nn as ex
from og_nn import *
m = ex._M; S5 = [0, 4, 8, 10, 6]
def run(rho, seed=0, law=np.array([2.0])):
    A = ex.amplitude(rho); dt = ex.CFG['dt_true']; T = ex.CFG['T']
    kb, kj, Fy, xi = params_from_theta(m, THETA_NOM)
    K0 = init_tangent(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, m['ndof'])
    C, _ = rayleigh(K0, m['M'], xi)
    ns = int(round(T/dt)); t = np.arange(ns+1)*dt; ag = excitation(t, A)
    n = m['ndof']; nb = m['nb']; M = m['M']; r = m['r']
    u = np.zeros(n); v = np.zeros(n); dj = np.zeros(nb); z = np.zeros(nb); dl = np.zeros(nb)
    ks = kb.copy(); J = m['isj'] == 1; ks[J] = kb[J]*kj[J]/(kb[J]+kj[J])      # series (monolithic) stiffness
    zero = np.zeros(nb, dtype=np.int64)
    f0, _, _, _, _, _ = assemble(u, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, False)
    a = (-M*r*ag[0]-C@v-f0)/M
    U = np.zeros((ns+1, n)); RJ = np.zeros((ns+1, n)); V = np.zeros((ns+1, n)); Pj = np.zeros(ns+1)
    for step in range(ns):
        un, vn, an = u.copy(), v.copy(), a.copy(); p = -M*r*ag[step+1]; uc = u.copy()
        for it in range(40):
            acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
            f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, True)
            R = M*acc+C@vel+f-p; Keff = K+(2/dt)*C+np.diag((4/dt**2)*M); du = np.linalg.solve(Keff, -R); uc = uc+du
            if np.linalg.norm(du) < 1e-13+1e-10*np.linalg.norm(uc) and it > 0: break
        acc = (4/dt**2)*(uc-un-dt*vn)-an; vel = (2/dt)*(uc-un)-vn
        f, K, djc, zc, dlc, Nb = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, law, dj, z, dl, True)
        fel, _, _, _, _, _ = assemble(uc, m['X'], m['conn'], m['dofmap'], m['L0'], ks, zero, kj, Fy, ALPHA, law, dj, z, dl, False)
        u, v, a, dj, z, dl = uc, vel, acc, djc, zc, dlc
        U[step+1] = u; V[step+1] = v; RJ[step+1] = f-fel
        Pj[step+1] = np.sum(((1-ALPHA)*Fy*0.5*(zc+z)*(djc-dj))[J]) if False else 0.0
    Yc = ex.truth_data(THETA_NOM, A); a_rms_meas = float(np.sqrt(np.mean(Yc[S5]**2)))
    e = RJ/(M*0.5*a_rms_meas)
    _, E, _, _, _ = simulate(m, THETA_NOM, dt, T, A, np.arange(n), want_energy=True, nbw=law)
    work_rj = float(np.sum(0.5*(RJ[1:]*V[1:]+RJ[:-1]*V[:-1]))*dt)            # work of the joint-induced force
    return dict(rho=rho, eom_equiv=float(np.mean(e**2)), eom_equiv_rms=float(np.sqrt(np.mean(e**2))),
                f_joint_rms=float(np.sqrt(np.mean(RJ**2))), inertial_scale=float(np.mean(M)*0.5*a_rms_meas),
                E_input=float(E[2, -1]), E_joint=float(E[4, -1]), E_visc=float(E[3, -1]), work_joint_force=work_rj)
if __name__ == '__main__':
    out = [run(r) for r in (0.5, 2.0, 5.0)]
    for o in out: print(json.dumps(o))
    json.dump(out, open('results_softpinn/diag_truth.json', 'w'))
