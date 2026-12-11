"""Tower study T1: Fisher identifiability vs activation ratio for three joint laws, stick null space,
MAC regime detection, and per-joint activation maps / force-slip loops for figures."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, itertools, multiprocessing as mp
import og_exp_tower as ex
from og_nn import *
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
LAWS = {'BW n=2': 2.0, 'BW n=4': 4.0, 'Dahl i=1': -1.0}

def work(args):
    lab, rho = args; law = np.array([LAWS[lab]])
    A = ex.amplitude(rho)
    F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=law)
    thl = THETA_NOM.copy(); thl[3] = np.log(1e7)
    D = y0-ex.model_output(thl, A, ex.ALL, nbw=law)
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    # activation map on the fine grid
    simulate(ex.M, THETA_NOM, ex.CFG['dt_fit'], ex.CFG['T'], A, ex.ALL, nbw=law); Npk = simulate.last['Npk']
    return lab, rho, F, U[:, :2], float(np.linalg.norm(D)/np.linalg.norm(y0)), (Npk/np.exp(THETA_NOM[3])).tolist()

def kmedoids3(D):
    n = D.shape[0]; best = None
    for med in itertools.combinations(range(n), 3):
        lab = np.argmin(D[:, med], axis=1); c = sum(D[i, med[lab[i]]] for i in range(n))
        if best is None or c < best[0]: best = (c, med, lab)
    return best[2]

if __name__ == '__main__':
    t0 = time.time()
    with mp.Pool(10) as p: res = p.map(work, [(l, r) for l in LAWS for r in RHOS])
    out = {(l, r): (F, U, dev, npk) for l, r, F, U, dev, npk in res}
    np.save('tower_F.npy', np.array([[out[(l, r)][0] for r in RHOS] for l in LAWS]))
    kap = np.exp(THETA_NOM[2]); J = {}
    for lab in LAWS:
        Fs = [out[(lab, r)][0][ex.LAY_T5].sum(0) for r in RHOS]
        sd = np.array([ex.crlb(F)[0] for F in Fs]); sdc = np.array([1/np.sqrt(F[3, 3]) for F in Fs])
        cond = [float(np.linalg.cond(F)) for F in Fs]
        ev0, V0 = np.linalg.eigh(0.5*(Fs[0]+Fs[0].T)); P0 = V0[:, :2]@V0[:, :2].T
        wF = np.array([0, 0, 0, 1., 0]); wv = np.array([0, -1/(1+kap), 1, 0, 0])
        eF = np.linalg.norm((np.eye(5)-P0)@wF)/np.linalg.norm(wF); evv = np.linalg.norm((np.eye(5)-P0)@wv)/np.linalg.norm(wv)
        w = [i for i, r in enumerate(RHOS) if 0.1-1e-9 <= r <= 0.75+1e-9]
        x = np.log([RHOS[i] for i in w]); y = np.log(sdc[w]); X = np.c_[x, np.ones_like(x)]; b = np.linalg.lstsq(X, y, rcond=None)[0]; r_ = y-X@b
        se = np.sqrt(np.sum(r_**2)/(len(x)-2)*np.linalg.inv(X.T@X)[0, 0])
        rF = {}
        for tau in (0.1, 0.03, 0.01):
            i = next((k for k, v in enumerate(sd[:, 3]) if v < tau), None); rF[tau] = float(np.sqrt(RHOS[i-1]*RHOS[i])) if i else None
        U = [out[(lab, r)][1] for r in RHOS]; n = len(RHOS); MAC = np.zeros((n, n))
        for i in range(n):
            for j in range(n): MAC[i, j] = np.mean(np.linalg.svd(U[i].T@U[j], compute_uv=False)**2)
        lb = kmedoids3(1-MAC); first = min(i for i in range(n) if lb[i] == lb[-1])
        rMAC = float(np.sqrt(RHOS[first-1]*RHOS[first])) if first > 0 else RHOS[0]
        lo, hi = rF[0.1], rF[0.01]; ok = lo is not None and hi is not None and min(lo, hi)-1e-9 <= rMAC <= max(lo, hi)+1e-9
        print('\n===== %s =====' % lab)
        print('null-space misalignment (rho=0.1, two smallest eigvecs): e_Fy %.2e   v %.2e' % (eF, evv))
        print('slope of sd(lnFy|others) on [0.1,0.75]: %.2f +/- %.2f (2se)' % (b[0], 2*se))
        print('sd(lnFy|others):', ' '.join('%.2e' % v for v in sdc))
        print('marginal sd(lnFy):', ' '.join('%.2e' % v for v in sd[:, 3]))
        print('cond(F):', ' '.join('%.1e' % v for v in cond))
        print('Fisher boundary rho_F(tau=0.1,0.03,0.01):', rF, '  MAC boundary %.3f -> %s' % (rMAC, 'inside' if ok else 'outside'))
        print('clusters', dict(zip(RHOS, lb.tolist())))
        J[lab] = dict(sd=sd.tolist(), sdc=sdc.tolist(), cond=cond, slope=float(b[0]), se=float(se), eF=float(eF), ev=float(evv),
                      rF={str(k): v for k, v in rF.items()}, rMAC=rMAC, inside=bool(ok), labels=lb.tolist(), MAC=MAC.tolist(),
                      dev=[out[(lab, r)][2] for r in RHOS], npk=[out[(lab, r)][3] for r in RHOS])
    J['rhos'] = RHOS; J['layout'] = ex.LAY_T5
    json.dump(J, open('tower_ident.json', 'w'))
    print('\nelapsed %.0fs' % (time.time()-t0))
