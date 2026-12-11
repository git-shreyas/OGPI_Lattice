"""Python twin of the MATLAB package OGPI_Lattice (reference numerics).
Planar steel truss; exact-length bar kinematics; each slip-prone bar is a series chain of an elastic bar and a
friction-type Bouc-Wen joint with internal state (dj, z); local operators are sub-stepped for robustness;
Newmark average acceleration with Newton iterations."""
import numpy as np
from numba import njit

EPS_S = 1e-3       # smoothing width of sign() in the Bouc-Wen law
ALPHA = 0.05       # post-slip stiffness ratio (fixed, known)
NBW = 2.0          # Bouc-Wen exponent (fixed, known)
SUB_FRAC = 0.3     # max joint-deformation increment per sub-step, in units of the yield displacement

# ---------------------------------------------------------------------------------------------- model
def build_model():
    W, H = 2.0, 1.5
    X = np.zeros((8, 2))
    for l in range(4):
        X[2*l] = [0.0, l*H]; X[2*l+1] = [W, l*H]
    conn, kind = [], []
    for l in range(3):                                  # chords
        conn.append((2*l, 2*l+2)); kind.append(0)
        conn.append((2*l+1, 2*l+3)); kind.append(0)
    for l in (1, 2, 3):                                 # horizontals
        conn.append((2*l, 2*l+1)); kind.append(1)
    conn += [(0, 3), (1, 2), (3, 4), (2, 5), (4, 7)]    # diagonals incl. two counter-diagonals
    kind += [1]*5
    conn = np.array(conn, dtype=np.int64); kind = np.array(kind)
    dofmap = -np.ones((8, 2), dtype=np.int64)
    d = 0
    for n in range(2, 8):
        dofmap[n, 0] = d; dofmap[n, 1] = d+1; d += 2
    E = 210e9
    A = np.where(kind == 0, 12e-4, 6e-4)
    L0 = np.linalg.norm(X[conn[:, 1]]-X[conn[:, 0]], axis=1)
    kb0 = E*A/L0
    isj = (kind == 1).astype(np.int64)                  # slip-prone connections: all bracing members
    M = np.zeros(d)
    mlev = {1: 1500.0, 2: 1500.0, 3: 3000.0}
    for n in range(2, 8):
        M[dofmap[n]] = mlev[n//2]
    r = np.zeros(d); r[0::2] = 1.0
    return dict(X=X, conn=conn, kind=kind, dofmap=dofmap, ndof=d, L0=L0, kb0=kb0, isj=isj, M=M, r=r, nb=len(conn))

# ---------------------------------------------------------------------------------------------- local operators
@njit(cache=True)
def hlaw(q, z, dy, P):
    """Rate factor h in  dz = q*h  (q = joint increment / yield displacement), d h/dz and d h/d(dj).
    P[0] > 0 : Bouc-Wen (beta = gamma = 1/2), exponent n = P[0].
    P[0] < 0 : Dahl law, dz = q (1 - z s)^i, i = -P[0].
    P[0] == 0: neural closure  h = (1 - s z) * exp(1.5 tanh(z o(z, s)/1.5)),  o = w2 . tanh(W1 [z, s] + b1) + b2,
               P[1:13] = W1 (6x2, row-major), P[13:19] = b1, P[19:25] = w2, P[25] = b2.
               Built-in structure: h(0, s) = 1 (elastic initial stiffness), h >= 0, |z| <= 1 as z -> s."""
    n0 = P[0]
    if n0 > 300.0:
        # round-5 review: truths INSIDE the closure's family but outside generalised Bouc-Wen and free-exponent Dahl.
        # P[0] = 301: two-stage law      h = 1 - (a|z|^n1 + (1-a)|z|^n2)(s/2 + 1/2),  P[1:4] = a, n1, n2
        # P[0] = 302: tension-compression h = 1 - |z|^n(z)(s/2 + 1/2),  n = P[1] for z >= 0, P[2] for z < 0
        # (saturation at |z| = 1 and h(0, s) = 1, as for the closure)
        w = q*z
        sq = np.sqrt(w*w+EPS_S*EPS_S)
        s = w/sq
        ds = EPS_S*EPS_S/(sq*sq*sq)
        az = abs(z)
        if n0 < 301.5:
            a = P[1]; n1 = P[2]; n2 = P[3]
            pz = a*az**n1+(1.0-a)*az**n2
            dpz = (a*n1*az**(n1-1.0)+(1.0-a)*n2*az**(n2-1.0))*np.sign(z)
        else:
            nn_ = P[1] if z >= 0.0 else P[2]
            pz = az**nn_
            dpz = nn_*az**(nn_-1.0)*np.sign(z)
        h = 1.0-pz*(0.5*s+0.5)
        dh_dz = -dpz*(0.5*s+0.5)-pz*0.5*ds*q
        dh_dd = -pz*0.5*ds*z/dy
    elif n0 > 200.0:
        # round-4 review: ASYMMETRIC Bouc-Wen, h = 1 - |z|^n (beta s + gamma), n = P[0]-200, beta = P[1], gamma = P[2]
        # (beta + gamma = 1 keeps saturation at |z| = 1, so the law stays inside the closure's family)
        nn_ = n0-200.0; be = P[1]; ga = P[2]
        w = q*z
        sq = np.sqrt(w*w+EPS_S*EPS_S)
        s = w/sq
        ds = EPS_S*EPS_S/(sq*sq*sq)
        az = abs(z)
        pz = az**nn_
        h = 1.0-pz*(be*s+ga)
        dpz = nn_*az**(nn_-1.0)*np.sign(z)
        dh_dz = -dpz*(be*s+ga)-pz*be*ds*q
        dh_dd = -pz*be*ds*z/dy
    elif n0 > 100.0:
        # review revision: PINCHED Bouc-Wen (out-of-family truth), h = h_BW(n) * (1 - zeta exp(-z^2/wp^2)),
        # n = P[0]-100, zeta = P[1], wp = P[2]; h(0, s) = 1 - zeta != 1, so it lies outside the closure's family
        nn_ = n0-100.0; zeta = P[1]; wp = P[2]
        w = q*z
        sq = np.sqrt(w*w+EPS_S*EPS_S)
        s = w/sq
        ds = EPS_S*EPS_S/(sq*sq*sq)
        az = abs(z)
        pz = az**nn_
        hb = 1.0-pz*(0.5*s+0.5)
        dpz = nn_*az**(nn_-1.0)*np.sign(z)
        dhb_dz = -dpz*(0.5*s+0.5)-pz*0.5*ds*q
        dhb_dd = -pz*0.5*ds*z/dy
        ex_ = np.exp(-z*z/(wp*wp))
        pi_ = 1.0-zeta*ex_
        dpi = zeta*ex_*2.0*z/(wp*wp)
        h = hb*pi_
        dh_dz = dhb_dz*pi_+hb*dpi
        dh_dd = dhb_dd*pi_
    elif n0 > 0.0:
        w = q*z
        sq = np.sqrt(w*w+EPS_S*EPS_S)
        s = w/sq
        ds = EPS_S*EPS_S/(sq*sq*sq)
        az = abs(z)
        pz = az**n0
        h = 1.0-pz*(0.5*s+0.5)
        dpz = n0*az**(n0-1.0)*np.sign(z)
        dh_dz = -dpz*(0.5*s+0.5)-pz*0.5*ds*q
        dh_dd = -pz*0.5*ds*z/dy
    elif n0 < 0.0:
        i = -n0
        sq = np.sqrt(q*q+EPS_S*EPS_S)
        s = q/sq
        ds = EPS_S*EPS_S/(sq*sq*sq)
        base = 1.0-z*s
        if base < 0.0: base = 0.0
        bp = base**(i-1.0) if i != 1.0 else 1.0
        h = base*bp
        dh_dz = -i*s*bp
        dh_dd = -i*z*ds*bp/dy
    else:
        sq = np.sqrt(q*q+EPS_S*EPS_S)
        s = q/sq
        dsdq = EPS_S*EPS_S/(sq*sq*sq)
        o = P[25]; do_dz = 0.0; do_ds = 0.0
        for k in range(6):
            a = np.tanh(P[1+2*k]*z+P[2+2*k]*s+P[13+k])
            o += P[19+k]*a
            sech2 = 1.0-a*a
            do_dz += P[19+k]*sech2*P[1+2*k]
            do_ds += P[19+k]*sech2*P[2+2*k]
        G = 1.5
        gr = z*o
        tg = np.tanh(gr/G)
        g = G*tg                       # bounded exponent: psi = exp(g) in [exp(-1.5), exp(1.5)]
        E = np.exp(g)
        B = 1.0-s*z
        if B < 0.0: B = 0.0
        h = B*E
        sg = 1.0-tg*tg
        dg_dz = sg*(o+z*do_dz)
        dg_ds = sg*z*do_ds
        dh_dz = (-s)*E+B*E*dg_dz
        dh_ds = (-z)*E+B*E*dg_ds
        dh_dd = dh_ds*dsdq/dy
    return h, dh_dz, dh_dd

@njit(cache=True)
def joint_step(delta, djn, zn, kb, kj, Fy, alpha, nbw):
    """One implicit step of the series bar + Bouc-Wen joint for a given bar elongation `delta`.
    Unknowns (dj, z).  Returns N, dN/ddelta, dj, z."""
    dy = Fy/kj
    dj = djn; z = zn
    for it in range(60):
        q = (dj-djn)/dy
        h, dh_dz, dh_dd = hlaw(q, z, dy, nbw)
        R1 = kb*(delta-dj)-alpha*kj*dj-(1.0-alpha)*Fy*z
        R2 = z-zn-q*h
        J11 = -kb-alpha*kj; J12 = -(1.0-alpha)*Fy
        J21 = -h/dy-q*dh_dd; J22 = 1.0-q*dh_dz
        det = J11*J22-J12*J21
        ddj = -(J22*R1-J12*R2)/det
        dz = -(-J21*R1+J11*R2)/det
        dj += ddj; z += dz
        if abs(ddj) < 1e-13*dy+1e-12*abs(dj) and abs(dz) < 1e-12:
            break
    q = (dj-djn)/dy
    h, dh_dz, dh_dd = hlaw(q, z, dy, nbw)
    J11 = -kb-alpha*kj; J12 = -(1.0-alpha)*Fy
    J21 = -h/dy-q*dh_dd; J22 = 1.0-q*dh_dz
    det = J11*J22-J12*J21
    ddjdd = -(J22*kb)/det
    return kb*(delta-dj), kb*(1.0-ddjdd), dj, z

@njit(cache=True)
def joint_local(delta, dl, djn, zn, kb, kj, Fy, alpha, nbw):
    """Sub-stepped local operator: increments of the bar elongation from the committed value dl to `delta`
    are split so that the joint moves at most SUB_FRAC*dy per sub-step (robust for large time steps)."""
    dy = Fy/kj
    nsub = int(np.ceil(abs(delta-dl)/(SUB_FRAC*dy)))
    if nsub < 1: nsub = 1
    if nsub > 600: nsub = 600
    dj = djn; z = zn
    N = 0.0; dN = kb
    for k in range(1, nsub+1):
        dk = dl+(delta-dl)*k/nsub
        N, dN, dj, z = joint_step(dk, dj, z, kb, kj, Fy, alpha, nbw)
    return N, dN, dj, z

# ---------------------------------------------------------------------------------------------- assembly operator
@njit(cache=True)
def assemble(u, X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, djn, zn, dln, commit):
    """Global restoring force f = B(u)^T N and consistent tangent K_T from the local operators."""
    ndof = u.shape[0]; nbar = conn.shape[0]
    f = np.zeros(ndof); K = np.zeros((ndof, ndof))
    djo = djn.copy(); zo = zn.copy(); dlo = dln.copy()
    Nb = np.zeros(nbar)
    for e in range(nbar):
        i = conn[e, 0]; j = conn[e, 1]
        di = dofmap[i]; dj_ = dofmap[j]
        ux = np.zeros(4)
        if di[0] >= 0:
            ux[0] = u[di[0]]; ux[1] = u[di[1]]
        if dj_[0] >= 0:
            ux[2] = u[dj_[0]]; ux[3] = u[dj_[1]]
        vx = X[j, 0]+ux[2]-X[i, 0]-ux[0]
        vy = X[j, 1]+ux[3]-X[i, 1]-ux[1]
        l = np.sqrt(vx*vx+vy*vy)
        delta = l-L0[e]
        nx = vx/l; ny = vy/l
        if isj[e] == 1:
            N, dN, dje, ze = joint_local(delta, dln[e], djn[e], zn[e], kb[e], kj[e], Fy, alpha, nbw)
            if commit:
                djo[e] = dje; zo[e] = ze; dlo[e] = delta
        else:
            N = kb[e]*delta; dN = kb[e]
        Nb[e] = N
        g = np.array([-nx, -ny, nx, ny])
        P = np.array([[1-nx*nx, -nx*ny], [-nx*ny, 1-ny*ny]])
        Kl = dN*np.outer(g, g)
        for a_ in range(2):
            for b_ in range(2):
                Kl[a_, b_] += (N/l)*P[a_, b_]
                Kl[a_, b_+2] -= (N/l)*P[a_, b_]
                Kl[a_+2, b_] -= (N/l)*P[a_, b_]
                Kl[a_+2, b_+2] += (N/l)*P[a_, b_]
        dofs = np.array([di[0], di[1], dj_[0], dj_[1]])
        for a_ in range(4):
            if dofs[a_] < 0: continue
            f[dofs[a_]] += N*g[a_]
            for b_ in range(4):
                if dofs[b_] < 0: continue
                K[dofs[a_], dofs[b_]] += Kl[a_, b_]
    return f, K, djo, zo, dlo, Nb

@njit(cache=True)
def init_tangent(X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, ndof):
    u0 = np.zeros(ndof); z = np.zeros(conn.shape[0])
    f, K, _, _, _, _ = assemble(u0, X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, z, z, z, False)
    return K

# ---------------------------------------------------------------------------------------------- time integration
@njit(cache=True)
def newmark(X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, M, C, r, bd, bk, ag, dt, outidx, want_energy, s0):
    """Newmark average acceleration + Newton.  s0 = initial state vector [u v dj z dl] (length 2n+3*nbar)."""
    ns = ag.shape[0]-1; n = M.shape[0]; nbar = conn.shape[0]
    u = s0[0:n].copy(); v = s0[n:2*n].copy()
    dj = s0[2*n:2*n+nbar].copy(); z = s0[2*n+nbar:2*n+2*nbar].copy(); dl = s0[2*n+2*nbar:2*n+3*nbar].copy()
    f0, K0, _, _, _, _ = assemble(u, X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, dj, z, dl, False)
    for q in range(bd.shape[0]): f0[bd[q]] += bk[q]*u[bd[q]]
    a = (-M*r*ag[0]-C@v-f0)/M
    Y = np.zeros((outidx.shape[0], ns+1)); E = np.zeros((6, ns+1)); Npk = np.zeros(nbar)
    nfail = 0
    for k in range(outidx.shape[0]): Y[k, 0] = a[outidx[k]]+ag[0]*r[outidx[k]]
    Ein = 0.0; Ed = 0.0; Eh = 0.0
    for step in range(ns):
        un = u.copy(); vn = v.copy(); an = a.copy()
        p = -M*r*ag[step+1]
        ucur = u.copy()
        conv = False
        for it in range(40):
            acc = (4.0/dt**2)*(ucur-un-dt*vn)-an
            vel = (2.0/dt)*(ucur-un)-vn
            f, K, djc, zc, dlc, Nb = assemble(ucur, X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, dj, z, dl, True)
            for q in range(bd.shape[0]):
                f[bd[q]] += bk[q]*ucur[bd[q]]; K[bd[q], bd[q]] += bk[q]
            R = M*acc+C@vel+f-p
            Keff = K+(2.0/dt)*C+np.diag((4.0/dt**2)*M)
            du = np.linalg.solve(Keff, -R)
            ucur = ucur+du
            if np.linalg.norm(du) < 1e-13+1e-10*np.linalg.norm(ucur) and it > 0:
                conv = True
                break
        if not conv: nfail += 1
        acc = (4.0/dt**2)*(ucur-un-dt*vn)-an
        vel = (2.0/dt)*(ucur-un)-vn
        f, K, djc, zc, dlc, Nb = assemble(ucur, X, conn, dofmap, L0, kb, isj, kj, Fy, alpha, nbw, dj, z, dl, True)
        if want_energy:
            Ein += -0.5*((vn*M*r).sum()*ag[step]+(vel*M*r).sum()*ag[step+1])*dt
            Ed += 0.5*(vn@(C@vn)+vel@(C@vel))*dt
            for e in range(nbar):
                if isj[e] == 1:
                    dy = Fy/kj[e]
                    zbar = 0.5*(z[e]+zc[e])
                    dh = (1.0-alpha)*Fy*zbar*(djc[e]-dj[e])
                    dstore = 0.5*(1.0-alpha)*Fy*dy*(zc[e]*zc[e]-z[e]*z[e])
                    Eh += dh-dstore
        u = ucur; v = vel; a = acc; dj = djc; z = zc; dl = dlc
        for e in range(nbar):
            if abs(Nb[e]) > Npk[e]: Npk[e] = abs(Nb[e])
        for k in range(outidx.shape[0]): Y[k, step+1] = a[outidx[k]]+ag[step+1]*r[outidx[k]]
        if want_energy:
            KE = 0.5*(v*M*v).sum()
            Es = 0.0
            for e in range(nbar):
                i = conn[e, 0]; j = conn[e, 1]
                di = dofmap[i]; dj_ = dofmap[j]
                ux = np.zeros(4)
                if di[0] >= 0:
                    ux[0] = u[di[0]]; ux[1] = u[di[1]]
                if dj_[0] >= 0:
                    ux[2] = u[dj_[0]]; ux[3] = u[dj_[1]]
                vx = X[j, 0]+ux[2]-X[i, 0]-ux[0]; vy = X[j, 1]+ux[3]-X[i, 1]-ux[1]
                dlen = np.sqrt(vx*vx+vy*vy)-L0[e]
                if isj[e] == 1:
                    dm = dlen-dj[e]
                    Es += 0.5*kb[e]*dm*dm+0.5*alpha*kj[e]*dj[e]**2+0.5*(1.0-alpha)*Fy*(Fy/kj[e])*z[e]**2
                else:
                    Es += 0.5*kb[e]*dlen*dlen
            for q in range(bd.shape[0]): Es += 0.5*bk[q]*u[bd[q]]**2
            E[0, step+1] = KE; E[1, step+1] = Es; E[2, step+1] = Ein; E[3, step+1] = Ed; E[4, step+1] = Eh
            E[5, step+1] = KE+Es+Ed+Eh-Ein
    sN = np.concatenate((u, v, dj, z, dl))
    return Y, E, Npk, sN, nfail

# ---------------------------------------------------------------------------------------------- driver
def rayleigh(K0, M, xi):
    Mi = 1.0/np.sqrt(M)
    A = (Mi[:, None]*K0)*Mi[None, :]
    w2 = np.linalg.eigvalsh(0.5*(A+A.T))
    w = np.sqrt(np.maximum(w2, 1e-12))
    a0 = 2*xi*w[0]*w[1]/(w[0]+w[1]); a1 = 2*xi/(w[0]+w[1])
    return a0*np.diag(M)+a1*K0, w/(2*np.pi)

def excitation(t, A=1.0, fmin=0.5, fmax=12.0, K=60, tramp=0.5, off=0.0):
    """Deterministic multi-sine ground acceleration (no RNG): rms-normalised then scaled by A."""
    k = np.arange(1, K+1)
    f = fmin+(fmax-fmin)*(k-0.5)/K
    ph = 2*np.pi*np.mod(k*0.6180339887498949+off, 1.0)
    T = t[-1]
    env = np.ones_like(t)
    m1 = t < tramp; m2 = t > T-tramp
    env[m1] = np.sin(0.5*np.pi*t[m1]/tramp)**2
    env[m2] = np.sin(0.5*np.pi*(T-t[m2])/tramp)**2
    s = np.zeros_like(t)
    for kk in range(K):
        s += np.cos(2*np.pi*f[kk]*t+ph[kk])
    s *= env
    s /= np.sqrt(K/2.0)
    return A*s

THETA_NOM = np.array([0.0, 0.0, np.log(4.0), np.log(15e3), np.log(0.02)])   # [ln sc, ln sb, ln kappa, ln Fy, ln xi]

def params_from_theta(m, theta):
    sc, sb = np.exp(theta[0]), np.exp(theta[1])
    kap = np.exp(theta[2]); Fy = np.exp(theta[3]); xi = np.exp(theta[4])
    kb = m['kb0']*np.where(m['kind'] == 0, sc, sb)
    return kb, kap*kb, Fy, xi

def state0(m): return np.zeros(2*m['ndof']+3*m['nb'])

def simulate(m, theta, dt, T, A, outidx, want_energy=False, ag=None, boundary=None, s0=None, tstart=0.0, nbw=NBW, off=0.0):
    nbw = np.atleast_1d(np.asarray(nbw, dtype=np.float64))
    kb, kj, Fy, xi = params_from_theta(m, theta)
    nd = m['ndof']
    bd = np.zeros(0, dtype=np.int64); bk = np.zeros(0)
    if boundary:
        bd = np.array([b[0] for b in boundary], dtype=np.int64); bk = np.array([b[1] for b in boundary])
    Kdamp = init_tangent(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, nbw, nd)
    C, freqs = rayleigh(Kdamp, m['M'], xi)      # damping built from the structure without boundary springs
    ns = int(round(T/dt)); t = tstart+np.arange(ns+1)*dt
    if ag is None: ag = excitation(t, A, off=off)
    if s0 is None: s0 = state0(m)
    Y, E, Npk, sN, nfail = newmark(m['X'], m['conn'], m['dofmap'], m['L0'], kb, m['isj'], kj, Fy, ALPHA, nbw, m['M'], C, m['r'],
                                   bd, bk, ag, dt, np.asarray(outidx, dtype=np.int64), want_energy, s0)
    simulate.last = dict(Npk=Npk, sN=sN, nfail=nfail, freqs=freqs)
    return Y, E, freqs, t, ag

def calibrate_amplitude(m, rho, theta=None, T=8.0, dt=0.005, off=0.0):
    """Amplitude A so that the peak force in the most loaded slip-prone bar of the ELASTIC model equals rho*Fy
    (rho = activation ratio)."""
    th = THETA_NOM.copy() if theta is None else theta.copy()
    Fy_nom = np.exp(th[3]); thl = th.copy(); thl[3] = np.log(1e7)
    simulate(m, thl, dt, T, 1.0, np.arange(m['ndof']), off=off)
    Nmax = simulate.last['Npk'][m['isj'] == 1].max()
    return rho*Fy_nom/Nmax

# ---------------------------------------------------------------------------------------------- measurement chain
def fir_lowpass(fs, fc, ntap=101):
    """Hann-windowed sinc low-pass (odd length), unit DC gain."""
    n = np.arange(ntap)-(ntap-1)//2
    h = 2*fc/fs*np.sinc(2*fc/fs*n)*(0.5+0.5*np.cos(2*np.pi*n/ntap))
    return h/h.sum()

def measure(Y, step, fs_data=200.0, fc=25.0, ntap=101):
    """Decimate model output (every `step` fine steps) then apply the zero-phase FIR (reflect-padded edges)."""
    Yd = Y[:, ::step]
    h = fir_lowpass(fs_data, fc, ntap); p = (ntap-1)//2
    out = np.zeros_like(Yd)
    for i in range(Yd.shape[0]):
        x = np.concatenate((Yd[i, p:0:-1], Yd[i], Yd[i, -2:-p-2:-1]))
        out[i] = np.convolve(x, h, mode='valid')
    return out
