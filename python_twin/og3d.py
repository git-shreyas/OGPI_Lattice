"""Three-dimensional version of the operator: a 30 m square-based self-supporting lattice transmission tower.
Space-truss members with exact (geometrically nonlinear) length; every face brace (horizontals and X-diagonals of
the four faces) is a bar in series with a hysteretic slip joint (same local operator as the planar models, one slip
load per joint allowed). Legs, plan bracing and cross-arm members are elastic. Newmark average acceleration + Newton.
Horizontal ground motion acts at plan angle phi from the transverse (x) axis."""
import numpy as np
from numba import njit
from og_het import joint_local, ALPHA
from og_nn import THETA_NOM, rayleigh, excitation, measure

LEVELS = [0.0, 4.0, 8.0, 12.0, 16.5, 21.0, 24.0, 27.0, 30.0]
RHO_S = 7850.0; E = 210e9

def half_width(z):
    return 3.0-(3.0-0.9)*min(z, 21.0)/21.0

def build_tower3d(m_lower=1200.0, m_upper=800.0, conn_factor=1.35):
    X = []; nl = len(LEVELS)
    for z in LEVELS:                                       # corners A(-,-) B(+,-) C(+,+) D(-,+)
        b = half_width(z); X += [[-b, -b, z], [b, -b, z], [b, b, z], [-b, b, z]]
    c = lambda l, k: 4*l+k
    tips = {}
    for name, xs, z, lt, lb in (('LL', -4.5, 24.0, 6, 5), ('LR', 4.5, 24.0, 6, 5), ('UL', -3.5, 30.0, 8, 7), ('UR', 3.5, 30.0, 8, 7)):
        tips[name] = (len(X), xs, lt, lb); X.append([xs, 0.0, z])
    X = np.array(X)
    conn, kind, area, face = [], [], [], []
    def add(i, j, k, a, f=-1): conn.append((i, j)); kind.append(k); area.append(a); face.append(f)
    for l in range(nl-1):                                  # legs
        a = 30e-4 if LEVELS[l] < 21.0 else 18e-4
        for k in range(4): add(c(l, k), c(l+1, k), 0, a)
    for l in range(1, nl):                                 # face horizontals (bolted)
        a = 6e-4 if LEVELS[l] < 21.0 else 4e-4
        for k in range(4): add(c(l, k), c(l, (k+1) % 4), 1, a, k)
    for l in range(nl-1):                                  # face X-bracing (bolted); face k = side between corners k and k+1
        a = 8e-4 if LEVELS[l] < 12.0 else (6e-4 if LEVELS[l] < 21.0 else 4e-4)
        for k in range(4):
            add(c(l, k), c(l+1, (k+1) % 4), 1, a, k); add(c(l, (k+1) % 4), c(l+1, k), 1, a, k)
    for l in (5, 6, 7, 8):                                 # plan (diaphragm) bracing at the cross-arm levels (elastic)
        add(c(l, 0), c(l, 2), 0, 6e-4); add(c(l, 1), c(l, 3), 0, 6e-4)
    for name, (tid, xs, lt, lb) in tips.items():           # cross-arms: tip to the two corners on its side at two levels
        ks = (0, 3) if xs < 0 else (1, 2)
        for k in ks: add(c(lt, k), tid, 0, 12e-4); add(c(lb, k), tid, 0, 10e-4)
    conn = np.array(conn, dtype=np.int64); kind = np.array(kind); area = np.array(area); face = np.array(face)
    nn = X.shape[0]; dofmap = -np.ones((nn, 3), dtype=np.int64); d = 0
    for n in range(4, nn):
        dofmap[n] = [d, d+1, d+2]; d += 3
    L0 = np.linalg.norm(X[conn[:, 1]]-X[conn[:, 0]], axis=1); kb0 = E*area/L0; isj = (kind == 1).astype(np.int64)
    mn = np.zeros(nn)
    for e, (i, j) in enumerate(conn):
        me = conn_factor*RHO_S*area[e]*L0[e]; mn[i] += 0.5*me; mn[j] += 0.5*me
    for name, (tid, xs, lt, lb) in tips.items(): mn[tid] += m_lower if name[0] == 'L' else m_upper
    M = np.zeros(d)
    for n in range(4, nn): M[dofmap[n]] = mn[n]
    return dict(X=X, conn=conn, kind=kind, dofmap=dofmap, ndof=d, L0=L0, kb0=kb0, isj=isj, M=M, nb=len(conn), area=area, face=face,
                tips={k: v[0] for k, v in tips.items()}, steel_mass=float(mn.sum()-2*(m_lower+m_upper)))

def rvec(m, phi):
    r = np.zeros(m['ndof']); r[0::3] = np.cos(phi); r[1::3] = np.sin(phi); return r

@njit(cache=True)
def assemble3d(u, X, conn, dofmap, L0, kb, isj, kj, Fyv, alpha, nbw, djn, zn, dln):
    ndof = u.shape[0]; nbar = conn.shape[0]
    f = np.zeros(ndof); K = np.zeros((ndof, ndof)); djo = djn.copy(); zo = zn.copy(); dlo = dln.copy(); Nb = np.zeros(nbar)
    for e in range(nbar):
        i = conn[e, 0]; j = conn[e, 1]; ux = np.zeros(6)
        for c in range(3):
            if dofmap[i, c] >= 0: ux[c] = u[dofmap[i, c]]
            if dofmap[j, c] >= 0: ux[3+c] = u[dofmap[j, c]]
        v = np.zeros(3)
        for c in range(3): v[c] = X[j, c]+ux[3+c]-X[i, c]-ux[c]
        l = np.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); delta = l-L0[e]; n = v/l
        if isj[e] == 1:
            N, dN, dje, ze = joint_local(delta, dln[e], djn[e], zn[e], kb[e], kj[e], Fyv[e], alpha, nbw)
            djo[e] = dje; zo[e] = ze; dlo[e] = delta
        else:
            N = kb[e]*delta; dN = kb[e]
        Nb[e] = N
        g = np.zeros(6); g[0:3] = -n; g[3:6] = n
        P = np.eye(3)-np.outer(n, n)
        Kl = dN*np.outer(g, g)
        for a_ in range(3):
            for b_ in range(3):
                t = (N/l)*P[a_, b_]
                Kl[a_, b_] += t; Kl[a_, b_+3] -= t; Kl[a_+3, b_] -= t; Kl[a_+3, b_+3] += t
        dofs = np.zeros(6, dtype=np.int64)
        for c in range(3): dofs[c] = dofmap[i, c]; dofs[3+c] = dofmap[j, c]
        for a_ in range(6):
            if dofs[a_] < 0: continue
            f[dofs[a_]] += N*g[a_]
            for b_ in range(6):
                if dofs[b_] >= 0: K[dofs[a_], dofs[b_]] += Kl[a_, b_]
    return f, K, djo, zo, dlo, Nb

@njit(cache=True)
def newmark3d(X, conn, dofmap, L0, kb, isj, kj, Fyv, alpha, nbw, M, C, r, ag, dt, outidx):
    ns = ag.shape[0]-1; n = M.shape[0]; nbar = conn.shape[0]
    u = np.zeros(n); v = np.zeros(n); dj = np.zeros(nbar); z = np.zeros(nbar); dl = np.zeros(nbar)
    a = -r*ag[0]
    Y = np.zeros((outidx.shape[0], ns+1)); Npk = np.zeros(nbar); nfail = 0
    for k in range(outidx.shape[0]): Y[k, 0] = a[outidx[k]]+ag[0]*r[outidx[k]]
    for step in range(ns):
        un = u.copy(); vn = v.copy(); an = a.copy(); p = -M*r*ag[step+1]; ucur = u.copy(); conv = False
        for it in range(40):
            acc = (4.0/dt**2)*(ucur-un-dt*vn)-an; vel = (2.0/dt)*(ucur-un)-vn
            f, K, djc, zc, dlc, Nb = assemble3d(ucur, X, conn, dofmap, L0, kb, isj, kj, Fyv, alpha, nbw, dj, z, dl)
            R = M*acc+C@vel+f-p; Keff = K+(2.0/dt)*C+np.diag((4.0/dt**2)*M)
            du = np.linalg.solve(Keff, -R); ucur = ucur+du
            if np.linalg.norm(du) < 1e-13+1e-10*np.linalg.norm(ucur) and it > 0:
                conv = True; break
        if not conv: nfail += 1
        acc = (4.0/dt**2)*(ucur-un-dt*vn)-an; vel = (2.0/dt)*(ucur-un)-vn
        f, K, djc, zc, dlc, Nb = assemble3d(ucur, X, conn, dofmap, L0, kb, isj, kj, Fyv, alpha, nbw, dj, z, dl)
        u = ucur; v = vel; a = acc; dj = djc; z = zc; dl = dlc
        for e in range(nbar):
            if abs(Nb[e]) > Npk[e]: Npk[e] = abs(Nb[e])
        for k in range(outidx.shape[0]): Y[k, step+1] = a[outidx[k]]+ag[step+1]*r[outidx[k]]
    return Y, Npk, nfail

def params3d(m, theta):
    sc, sb = np.exp(theta[0]), np.exp(theta[1]); kap = np.exp(theta[2]); Fy = np.exp(theta[3]); xi = np.exp(theta[4])
    kb = m['kb0']*np.where(m['kind'] == 0, sc, sb); return kb, kap*kb, Fy, xi

def tangent0(m, theta, nbw=np.array([2.0])):
    kb, kj, Fy, xi = params3d(m, theta); z0 = np.zeros(m['nb'])
    return assemble3d(np.zeros(m['ndof']), m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy*np.ones(m['nb']), ALPHA, nbw, z0, z0, z0)[1]

def simulate3d(m, theta, dt, T, A, outidx, phi=0.0, nbw=np.array([2.0]), fyfac=None, off=0.0, ag=None):
    kb, kj, Fy, xi = params3d(m, theta); Fyv = Fy*(np.ones(m['nb']) if fyfac is None else np.asarray(fyfac, float))
    C, freqs = rayleigh(tangent0(m, theta, nbw), m['M'], xi)
    ns = int(round(T/dt)); t = np.arange(ns+1)*dt
    if ag is None: ag = excitation(t, A, off=off)
    Y, Npk, nfail = newmark3d(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fyv, ALPHA, nbw, m['M'], C, rvec(m, phi), ag, dt,
                              np.asarray(outidx, dtype=np.int64))
    simulate3d.last = dict(Npk=Npk, nfail=nfail, freqs=freqs); return Y

def amplitude3d(m, rho, phi=0.0, T=8.0, dt=0.0025):
    th = THETA_NOM.copy(); th[3] = np.log(1e7)
    simulate3d(m, th, dt, T, 1.0, [0], phi=phi); return rho*np.exp(THETA_NOM[3])/simulate3d.last['Npk'][m['isj'] == 1].max()
