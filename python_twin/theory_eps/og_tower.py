"""Planar model of a 30 m self-supporting steel lattice transmission tower (transverse plane), in the same
operator form as the 12-DOF lattice: legs and cross-arm chords are elastic (kind 0, scaled by s_c); every
bracing member (horizontals and X-diagonals) is a bar in series with a bolted slip joint (kind 1, scaled by s_b).
Geometry: tapered body 6.0 m -> 1.8 m wide from 0 to 21 m, straight top hamper to 30 m, two cross-arm levels.
"""
import numpy as np

LEVELS = [0.0, 4.0, 8.0, 12.0, 16.5, 21.0, 24.0, 27.0, 30.0]
RHO_S = 7850.0; E = 210e9

def half_width(y):
    return 3.0-(3.0-0.9)*min(y, 21.0)/21.0

def build_tower(m_lower=1200.0, m_upper=800.0, conn_factor=1.35):
    X = []
    for y in LEVELS:
        b = half_width(y); X += [[-b, y], [b, y]]
    nlev = len(LEVELS)
    L = lambda l: 2*l; R = lambda l: 2*l+1
    # cross-arm tips: lower arms at 24 m (span 4.5 m), upper arms at 30 m (span 3.5 m)
    tips = {'LL': (-4.5, 24.0, 6, 5), 'LR': (4.5, 24.0, 6, 5), 'UL': (-3.5, 30.0, 8, 7), 'UR': (3.5, 30.0, 8, 7)}
    tip_id = {}
    for k, (x, y, lt, lb) in tips.items():
        tip_id[k] = len(X); X.append([x, y])
    X = np.array(X)
    conn, kind, area = [], [], []
    def add(i, j, k, a): conn.append((i, j)); kind.append(k); area.append(a)
    for l in range(nlev-1):                                   # legs (elastic primary members)
        a = 30e-4 if LEVELS[l] < 21.0 else 18e-4
        add(L(l), L(l+1), 0, a); add(R(l), R(l+1), 0, a)
    for l in range(1, nlev):                                  # horizontals (bolted, slip-prone)
        add(L(l), R(l), 1, 6e-4 if LEVELS[l] < 21.0 else 4e-4)
    for l in range(nlev-1):                                   # X-bracing (bolted, slip-prone)
        a = 8e-4 if LEVELS[l] < 12.0 else (6e-4 if LEVELS[l] < 21.0 else 4e-4)
        add(L(l), R(l+1), 1, a); add(R(l), L(l+1), 1, a)
    for k, (x, y, lt, lb) in tips.items():                    # cross-arm chords (elastic)
        side = L if x < 0 else R
        add(side(lt), tip_id[k], 0, 12e-4); add(side(lb), tip_id[k], 0, 10e-4)
    conn = np.array(conn, dtype=np.int64); kind = np.array(kind); area = np.array(area)
    nn = X.shape[0]
    dofmap = -np.ones((nn, 2), dtype=np.int64); d = 0
    for n in range(2, nn):
        dofmap[n, 0] = d; dofmap[n, 1] = d+1; d += 2
    L0 = np.linalg.norm(X[conn[:, 1]]-X[conn[:, 0]], axis=1)
    kb0 = E*area/L0
    isj = (kind == 1).astype(np.int64)
    mn = np.zeros(nn)                                          # steel self-weight lumped to the end nodes
    for e, (i, j) in enumerate(conn):
        me = conn_factor*RHO_S*area[e]*L0[e]; mn[i] += 0.5*me; mn[j] += 0.5*me
    mn[tip_id['LL']] += m_lower; mn[tip_id['LR']] += m_lower      # conductor + insulator string (tributary)
    mn[tip_id['UL']] += m_upper; mn[tip_id['UR']] += m_upper      # earth wire + fittings
    M = np.zeros(d)
    for n in range(2, nn): M[dofmap[n]] = mn[n]
    r = np.zeros(d); r[0::2] = 1.0
    return dict(X=X, conn=conn, kind=kind, dofmap=dofmap, ndof=d, L0=L0, kb0=kb0, isj=isj, M=M, r=r, nb=len(conn),
                area=area, tips=tip_id, nlev=nlev, steel_mass=float(mn.sum()-2*(m_lower+m_upper)))

def xdof(m, node): return int(m['dofmap'][node, 0])
def ydof(m, node): return int(m['dofmap'][node, 1])
