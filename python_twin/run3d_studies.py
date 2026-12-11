"""Python twin of ogpi3_studies.m (identical definitions) for cross-checking the MATLAB 3D-tower results."""
import os, sys, json
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, time, multiprocessing as mp
from og3d import build_tower3d, simulate3d, assemble3d, params3d, tangent0
from og_nn import THETA_NOM, measure
T = 6.0; DT = 1e-3; LAW = np.array([2.0]); M = build_tower3d(); h = 1e-3
node = lambda l, k: 4*(l-1)+(k-1)
OUT = [int(M['dofmap'][node(l, k), q]) for (l, k) in ((4, 3), (6, 3), (9, 3), (9, 1)) for q in (0, 1)]
def meas(Y): return measure(Y, int(round(1/200.0/DT)), 200.0)
def amp(rho, phi):
    th = THETA_NOM.copy(); th[3] = np.log(1e7); simulate3d(M, th, 0.0025, T, 1.0, [0], phi=phi, nbw=LAW)
    return rho*np.exp(THETA_NOM[3])/simulate3d.last['Npk'][M['isj'] == 1].max()
def sim(a):
    th, A, phi, ff = a; Y = simulate3d(M, np.asarray(th), DT, T, A, OUT, phi=phi, nbw=LAW, fyfac=ff); return meas(Y), simulate3d.last['Npk'], simulate3d.last['nfail']
if __name__ == '__main__':
    pool = mp.Pool(10); R = {}; t0 = time.time()
    # S1
    phis = [0, 22.5, 45, 67.5, 90]; As = [amp(2.0, p*np.pi/180) for p in phis]
    S1 = pool.map(sim, [(THETA_NOM, A, p*np.pi/180, None) for A, p in zip(As, phis)])
    for p, A, (y, npk, nf) in zip(phis, As, S1):
        r = npk/np.exp(THETA_NOM[3]); s = [int(np.sum(r[M['face'] == k] >= 0.8)) for k in range(4)]; mx = [float(r[M['face'] == k].max()) for k in range(4)]
        print('S1 phi=%5.1f: A=%.3f  joints>=0.8Fy %s  max N/Fy %s  nfail %d' % (p, A, s, np.round(mx, 2), nf)); R.setdefault('S1', []).append([p, A]+s+mx)
    # S2
    S2 = []
    for rho in [0.2, 0.35, 0.5, 1.0, 2.0]:
        A = amp(rho, 0.0); jobs = [(THETA_NOM, A, 0.0, None)]
        for k in range(5):
            d = np.zeros(5); d[k] = h; jobs += [(THETA_NOM+d, A, 0.0, None), (THETA_NOM-d, A, 0.0, None)]
        Ys = [x[0] for x in pool.map(sim, jobs)]; y0 = Ys[0]; sig = 0.03*np.sqrt(np.mean(y0**2))
        J = np.array([(Ys[1+2*k]-Ys[2+2*k]).ravel(order='F')/(2*h) for k in range(5)]).T/sig; F = J.T@J
        sd5 = np.sqrt(np.linalg.inv(F)[3, 3]); i4 = [0, 1, 3, 4]; sdk = np.sqrt(np.linalg.inv(F[np.ix_(i4, i4)])[2, 2]); sdc = 1/np.sqrt(F[3, 3])
        print('S2 rho=%.2f: sd5 %.3e  sd_kappa %.3e  sd_cond %.3e' % (rho, sd5, sdk, sdc)); S2.append([rho, sd5, sdk, sdc])
    S2 = np.array(S2); print('S2 slope [0.2,0.5]: %.2f' % np.polyfit(np.log(S2[:3, 0]), np.log(S2[:3, 3]), 1)[0]); R['S2'] = S2.tolist()
    # S3
    Fsum = np.zeros((7, 7)); S3 = []
    for p in [0, 45, 90]:
        phi = p*np.pi/180; A = amp(1.5, phi); jobs = [(THETA_NOM, A, phi, None)]
        for k in range(4):
            fp = np.ones(M['nb']); fm = np.ones(M['nb']); fp[M['face'] == k] = np.exp(h); fm[M['face'] == k] = np.exp(-h); jobs += [(THETA_NOM, A, phi, fp), (THETA_NOM, A, phi, fm)]
        for i in (0, 1, 4):
            d = np.zeros(5); d[i] = h; jobs += [(THETA_NOM+d, A, phi, None), (THETA_NOM-d, A, phi, None)]
        Ys = [x[0] for x in pool.map(sim, jobs)]; sig = 0.03*np.sqrt(np.mean(Ys[0]**2))
        J = np.array([(Ys[1+2*k]-Ys[2+2*k]).ravel(order='F')/(2*h) for k in range(7)]).T/sig; F = J.T@J
        sd = np.sqrt(np.diag(np.linalg.inv(F))[:4])
        if p in (0, 90): Fsum += F
        print('S3 phi=%4d: sd(ln F_y face) %s' % (p, ' '.join('%.2e' % v for v in sd))); S3.append([p]+sd.tolist())
    sd = np.sqrt(np.diag(np.linalg.inv(Fsum))[:4]); print('S3 two records: %s' % ' '.join('%.2e' % v for v in sd)); S3.append([-1]+sd.tolist()); R['S3'] = S3
    json.dump(R, open('results_3d/studies_python.json', 'w')); print('elapsed %.0fs' % (time.time()-t0))
