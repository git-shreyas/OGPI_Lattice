"""B1 illustration: penalties of the joint rate law along the scale orbit (F_y, z) -> (lambda F_y, z/lambda), which leaves the
joint force (1-alpha) F_y z, the force balance, the equations of motion and the data unchanged.
Evaluated on the TRUE trajectory (lattice, Bouc-Wen n=2, rho = 2, data time step), all eight joints:
  rate residual in units of z:    r_z(lambda)  = dz/lambda - (d delta_j k_j/(lambda F_y)) h(z/lambda, s)
  rate residual in force units (exact sign function):   r_F(lambda)  = (lambda F_y/F_y,nom) r_z(lambda)
Mean squares are normalised by the mean square of dz along the truth. Proposition (Paper B): r_z^2 falls as lambda^-2 for
large lambda; r_F^2 tends to (F_y/F_nom)^2 x mean square of (dz - d delta_j k_j/F_y), the departure from the elastic law.
Run from python_twin/:  python b1_orbit.py  -> results_review/b1_orbit.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
import og_exp_nn as ex
from og_nn import *
m = ex._M
LAW = np.array([2.0])

def joint_states(rho):
    A = ex.amplitude(rho); dt = ex.CFG['dt_true']; T = ex.CFG['T']
    kb, kj, Fy, xi = params_from_theta(m, THETA_NOM)
    K0 = init_tangent(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, m['ndof'])
    C, _ = rayleigh(K0, m['M'], xi)
    ns = int(round(T/dt)); t = np.arange(ns+1)*dt; ag = excitation(t, A)
    n = m['ndof']; nb = m['nb']; M = m['M']; r = m['r']
    u = np.zeros(n); v = np.zeros(n); dj = np.zeros(nb); z = np.zeros(nb); dl = np.zeros(nb)
    f0, _, _, _, _, _ = assemble(u, m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, LAW, dj, z, dl, False)
    a = (-M*r*ag[0]-C@v-f0)/M
    DJ = np.zeros((ns+1, nb)); Z = np.zeros((ns+1, nb))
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
        DJ[step+1] = dj; Z[step+1] = z
    J = np.where(m['isj'] == 1)[0]
    return DJ[:, J], Z[:, J], kj[J], Fy, dt

if __name__ == '__main__':
    rho = 2.0
    DJ, Z, kj, Fy, dt = joint_states(rho)
    dZ = np.diff(Z, axis=0)/dt; dD = np.diff(DJ, axis=0)/dt; Zm = 0.5*(Z[1:]+Z[:-1])
    dy = Fy/kj[None, :]
    def hvec(zz, q):   # Bouc-Wen n=2, beta=gamma=1/2, exact sign of (joint rate x z)
        return 1.0-np.abs(zz)**2*(0.5*np.sign(q*zz)+0.5)
    ref = np.mean(dZ**2)
    lams = [1, 1.5, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000]
    rows = []
    q = dD*dt/dy          # joint increment per step in yield displacements (sign carries s)
    for lam in lams:
        rz = dZ/lam-(dD/(lam*dy))*hvec(Zm/lam, q/lam)
        Pz = float(np.mean(rz**2)/ref); PF = float(lam**2*Pz)
        rows.append(dict(lam=lam, Pz=Pz, PF=PF)); print('lambda %7.1f   z-units %.3e   force units %.3e' % (lam, Pz, PF), flush=True)
    elastic = float(np.mean((dZ-dD/dy)**2)/ref)
    print('limit of force-unit penalty (departure from elastic law): %.3e' % elastic)
    json.dump(dict(rho=rho, rows=rows, elastic_limit=elastic, max_abs_z=float(np.abs(Z).max())), open('results_review/b1_orbit.json', 'w'), indent=1)
