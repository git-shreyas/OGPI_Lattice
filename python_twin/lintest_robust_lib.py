"""Review revision (M3): robustness of the linearity-test detector (lattice, layout S5).
 (A) linear model-form error: the data contain horizontal springs at the two top nodes that the linear model omits;
 (B) the same data with the spring stiffness added as a free parameter of the linear model;
 (C) no model error, but the noise level estimated from a 1 s pre-trigger (noise-only) segment of each channel instead of
     being known. The ratio of a high-band (35-95 Hz) estimate to the true sigma is also recorded: in this measurement
     chain (decimation before filtering) it is biased by aliased response, so a pre-trigger segment is needed."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np
import og_exp_nn as ex
from og_nn import THETA_NOM
LAY = [0, 4, 8, 10, 6]; BDOF = (8, 10)
def sigma_hat(Yd, fs=200.0, band=(35.0, 95.0)):
    n = Yd.shape[1]; f = np.fft.rfftfreq(n, 1/fs); k = (f >= band[0]) & (f <= band[1])
    X = np.fft.rfft(Yd, axis=1); return float(np.sqrt(np.mean(np.abs(X[:, k])**2)/n))
def lm(res, x0, lo, hi, maxit=30):
    x = x0.copy(); r = res(x); c = 0.5*r@r; lam = 1e-2
    for it in range(maxit):
        J = np.array([(res(x+h)-r)/1e-3 for h in np.eye(len(x))*1e-3]).T; g = J.T@r; H = J.T@J; ok = False
        for _ in range(8):
            xn = np.clip(x+np.clip(np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H), 1e-12)), -g), -1, 1), lo, hi)
            rn = res(xn); cn = 0.5*rn@rn
            if cn < c: rel = (c-cn)/c; x, r, c = xn, rn, cn; lam = max(lam/3, 1e-9); ok = True; break
            lam *= 4
        if not ok or rel < 1e-6: break
    return x, c
def job(a):
    case, law, rho, seed, kbd = a; L = np.array([law]); A = ex.amplitude(rho); rng = np.random.default_rng(1000+seed)
    bnd = [(BDOF[0], kbd), (BDOF[1], kbd)] if case in ('A', 'B') else None
    Yc = ex.truth_data(THETA_NOM, A, nbw=L, boundary=bnd); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[LAY]
    s_band = sigma_hat(Yd)
    if case == 'C':
        pre = sig[0]*np.random.default_rng(5000+seed).standard_normal((len(LAY), 200)); s_use = float(np.sqrt(np.mean(pre**2)))
    else:
        s_use = sig[0]
    th0 = THETA_NOM.copy(); th0[3] = np.log(1e7)
    def model(x):
        th = th0.copy(); th[[0, 1, 4]] = x[:3]
        b = [(BDOF[0], np.exp(x[3])), (BDOF[1], np.exp(x[3]))] if case == 'B' else None
        return ex.model_output(th, A, LAY, nbw=L, boundary=b)
    res = lambda x: ((model(x)-Yd)/s_use).ravel()
    if case == 'B':
        x0 = np.r_[th0[[0, 1, 4]], np.log(1e3)]; lo = np.r_[ex.LO[[0, 1, 4]], np.log(1.0)]; hi = np.r_[ex.HI[[0, 1, 4]], np.log(1e9)]
    else:
        x0 = th0[[0, 1, 4]]; lo = ex.LO[[0, 1, 4]]; hi = ex.HI[[0, 1, 4]]
    x, c = lm(res, x0, lo, hi)
    return dict(case=case, law=law, rho=rho, seed=seed, kbd=kbd, cost_floor=float(c/(0.5*Yd.size)), sig_ratio=float(s_use/sig[0]), band_ratio=float(s_band/sig[0]), x=x.tolist())
