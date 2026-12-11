"""Mock-review analysis 1: does the MARGINAL slip-load bound sd(ln F_y) (all five parameters unknown) scale as rho^-2m
in the stick window, as Corollary cor:null predicts at leading order?  Also checks that the finite-difference
sensitivities resolve it, by repeating every Fisher matrix with several FD steps h (log-parameter units).

For each law and level: central-FD Jacobian of all 12 channels w.r.t. the five log-parameters, noise sigma as in
channel_info (3% of the global rms, response-proportional), restricted to the layout used throughout; then
  I_c = |j_F|^2                       conditional information (others known)
  I_k = |P_perp(s_c, s_b, xi) j_F|^2  kappa known
  I_5 = |P_perp(s_c, s_b, kappa, xi) j_F|^2   marginal information (all unknown), by QR projection
plus the eigenvalues of the 5x5 Fisher matrix.  sd = I^-0.5.
The smoothing width of sgn is whatever EPS_S is set to in og_core.py/og_nn.py of the directory this runs from
(exact sign: run from a copy with EPS_S = 1e-6; delete __pycache__ there, numba caches the constant).
Run:  STRUCT=lattice|tower DTFAC=1|0.5 HS=1e-2,3e-3,1e-3,3e-4 python run_marginal.py
  -> results_review/marginal_<struct>_eps<EPS_S>_dtfac<f>.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, json, time, multiprocessing as mp
import og_nn
STRUCT = os.environ.get('STRUCT', 'lattice'); DTFAC = float(os.environ.get('DTFAC', '1'))
HS = [float(x) for x in os.environ.get('HS', '1e-2,3e-3,1e-3,3e-4').split(',')]
if STRUCT == 'tower':
    import og_exp_tower as ex; LAY = list(ex.LAY_T5); LAWS = [2.0, 4.0, -1.0]
else:
    import og_exp_nn as ex; LAY = [0, 4, 8, 10, 6]; LAWS = [2.0, 4.0, -1.0, -2.0]
ex.CFG['dt_fit'] *= DTFAC; ex.CFG['dt_true'] *= DTFAC
from og_nn import THETA_NOM
RHOS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.25, 0.3, 0.35, 0.5, 0.75]
MM = {2.0: 2, 4.0: 4, -1.0: 1, -2.0: 1}

def proj_info(Js, k, others):
    Q, _ = np.linalg.qr(Js[:, others]); v = Js[:, k]; v = v-Q@(Q.T@v)
    return float(v@v)

def job(a):
    law, rho = a; L = np.array([law]); A = ex.amplitude(rho); nd = ex._M['ndof'] if hasattr(ex, '_M') else ex.M['ndof']
    out = np.arange(nd)
    f = lambda th: ex.model_output(th, A, out, nbw=L)
    y0 = f(THETA_NOM); sig = ex.noise_sigma(y0); nt = y0.shape[1]
    res = dict(law=law, m=MM[law], rho=rho, dt_fit=ex.CFG['dt_fit'], eps=float(og_nn.EPS_S), by_h={})
    for h in HS:
        J = ex.jac_fd(f, THETA_NOM, range(5), h=h)
        Js = np.concatenate([J[i*nt:(i+1)*nt]/sig[i] for i in LAY], axis=0)
        FS = Js.T@Js
        ev = np.linalg.eigvalsh(0.5*(FS+FS.T))
        I_c = float(FS[3, 3]); I_k = proj_info(Js, 3, [0, 1, 4]); I_5 = proj_info(Js, 3, [0, 1, 2, 4])
        res['by_h']['%g' % h] = dict(I_c=I_c, I_k=I_k, I_5=I_5, sd_c=I_c**-0.5, sd_k=I_k**-0.5, sd_5=I_5**-0.5,
                                     ev=ev.tolist(), sd_5_inv=float(np.sqrt(abs(np.linalg.inv(FS)[3, 3]))))
    return res

if __name__ == '__main__':
    t0 = time.time()
    jobs = [(l, r) for l in LAWS for r in RHOS]
    with mp.Pool(min(int(os.environ.get('NPROC', '8')), len(jobs))) as p: R = p.map(job, jobs, chunksize=1)
    name = 'marginal_%s_eps%g_dtfac%g' % (STRUCT, og_nn.EPS_S, DTFAC)
    json.dump(dict(struct=STRUCT, dtfac=DTFAC, eps=float(og_nn.EPS_S), hs=HS, rhos=RHOS, results=R),
              open('results_review/%s.json' % name, 'w'))
    for r in R:
        print(r['law'], r['rho'], ' '.join('h=%s sd5=%.4g sdk=%.4g sdc=%.4g' % (h, v['sd_5'], v['sd_k'], v['sd_c']) for h, v in r['by_h'].items()))
    print('%s: %d jobs, %.1f min' % (name, len(jobs), (time.time()-t0)/60))
