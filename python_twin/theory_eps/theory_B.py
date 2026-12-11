"""Numerical check of Proposition B (linearity test <-> slip-load information) and of the refined stick-regime structure.
For each joint law and activation level, on the baseline layout (S5 lattice / T5 tower):
  lambda   = ||P_perp D||^2 / sigma^2   (noncentrality of the linear-fit statistic; P_perp: complement of the
             linear-model sensitivities to ln s_c, ln s_b, ln xi; D = Y_nl - Y_lin)
  I_k      = Fisher information on ln F_y with kappa known and (s_c, s_b, xi) free (Schur complement)
  I_5      = same with kappa also free (5-parameter marginal), I_c = all others known
  ratio    = m^2 lambda / I_k        (Proposition B predicts -> 1 as rho -> 0)
  block    = Fisher 2x2 block on (e_Fy, v): correlation and F_vv/F_FF (Lemma predicts -> 1 and (a/m)^2, a = kappa/(1+kappa))
STRUCT=lattice|tower."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
STRUCT = os.environ.get('STRUCT', 'tower')
import numpy as np, json, time, multiprocessing as mp
if STRUCT == 'tower':
    import og_exp_tower as ex; LAY = ex.LAY_T5
else:
    import og_exp_nn as ex; LAY = [0, 4, 8, 10, 6]
from og_nn import THETA_NOM
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; LAWS = [2.0, 4.0, -1.0]; MM = {2.0: 2, 4.0: 4, -1.0: 1}
def job(a):
    law, rho = a; L = np.array([law]); A = ex.amplitude(rho); nd = ex._M['ndof'] if hasattr(ex, '_M') else ex.M['ndof']
    out = list(range(nd))
    F, sig, y0 = ex.channel_info(THETA_NOM, A, nbw=L)          # per-channel 5x5 Fisher, all channels
    thl = THETA_NOM.copy(); thl[3] = np.log(1e7)
    f = lambda th: ex.model_output(th, A, out, nbw=L)
    ylin = f(thl); D = (y0-ylin)[LAY]
    J = ex.jac_fd(f, thl, [0, 1, 4])                              # linear-model sensitivities, all channels
    nt = y0.shape[1]; Js = np.concatenate([J[i*nt:(i+1)*nt] for i in LAY], axis=0)
    s = sig[LAY][0]
    Q, _ = np.linalg.qr(Js); d = D.ravel(); dperp = d-Q@(Q.T@d)
    lam = float(dperp@dperp)/s**2
    FS = F[LAY].sum(0)
    i4 = [0, 1, 3, 4]; F4 = FS[np.ix_(i4, i4)]
    I_k = 1.0/np.linalg.inv(F4)[2, 2]; I_5 = 1.0/np.linalg.inv(FS)[3, 3]; I_c = FS[3, 3]
    kap = np.exp(THETA_NOM[2]); v = np.array([0, -1/(1+kap), 1, 0, 0]); eF = np.array([0, 0, 0, 1., 0])
    Fff = eF@FS@eF; Fvv = v@FS@v; Ffv = eF@FS@v
    return dict(law=law, rho=rho, m=MM[law], lam=lam, I_k=float(I_k), I_5=float(I_5), I_c=float(I_c), N=int(D.size),
                ratio=float(MM[law]**2*lam/I_k), corr=float(Ffv/np.sqrt(Fff*Fvv)), vv_ff=float(Fvv/Fff), a=float(kap/(1+kap)),
                dev=float(np.linalg.norm(D)/np.linalg.norm(y0[LAY])))
if __name__ == '__main__':
    t0 = time.time()
    with mp.Pool(10) as p: R = p.map(job, [(l, r) for l in LAWS for r in RHOS])
    json.dump(R, open('../results_theory/theoryB_%s_eps1e-6.json' % STRUCT, 'w'))
    for l in LAWS:
        x = [q for q in R if q['law'] == l]; m = MM[l]
        print('%s law %g (m=%d)' % (STRUCT, l, m))
        print('  ratio m^2 lam / I_k :', ' '.join('%.3f' % q['ratio'] for q in x))
        print('  corr(e_F, v) block  :', ' '.join('%.4f' % q['corr'] for q in x))
        print('  F_vv/F_FF  [pred %.3f]:' % ((x[0]['a']/m)**2), ' '.join('%.3f' % q['vv_ff'] for q in x))
        print('  sd_k = I_k^-1/2     :', ' '.join('%.1e' % q['I_k']**-0.5 for q in x))
        print('  sd_5 = I_5^-1/2     :', ' '.join('%.1e' % q['I_5']**-0.5 for q in x))
    print('elapsed %.0fs' % (time.time()-t0))
