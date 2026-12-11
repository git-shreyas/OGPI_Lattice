import numpy as np
from og_core import *

CFG = dict(T=4.0, dt_fit=0.000625, dt_true=0.0003125, fs=200.0, noise=0.03)
LO = np.array([-2.0, -2.0, np.log(0.3), np.log(300.0), np.log(1e-3)])
HI = np.array([2.0, 2.0, np.log(60.0), np.log(3e6), np.log(0.3)])
PNAMES = ['ln s_c', 'ln s_b', 'ln kappa', 'ln F_y', 'ln xi']
_M = build_model()
_AMP_CACHE = {}

def amplitude(rho, off=0.0):
    key = (round(rho, 6), off)
    if key not in _AMP_CACHE:
        _AMP_CACHE[key] = calibrate_amplitude(_M, rho, T=CFG['T'], dt=0.0025, off=off)
    return _AMP_CACHE[key]

def ramp_ag(t, A_low, A_high, t1=1.8, t2=2.2, off=0.0):
    """Excitation whose amplitude steps smoothly from A_low (stick regime) to A_high (slip regime) between t1 and t2."""
    w = np.clip((t-t1)/(t2-t1), 0.0, 1.0); w = 0.5-0.5*np.cos(np.pi*w)
    return excitation(t, 1.0, off=off)*(A_low+(A_high-A_low)*w)

def model_output(theta, A, outidx, off=0.0, boundary=None, nbw=NBW, dt=None, T=None, ag_fun=None):
    dt = CFG['dt_fit'] if dt is None else dt; T = CFG['T'] if T is None else T
    ag = None
    if ag_fun is not None:
        ns = int(round(T/dt)); ag = ag_fun(np.arange(ns+1)*dt)
    Y, _, _, _, _ = simulate(_M, theta, dt, T, A, outidx, boundary=boundary, off=off, nbw=nbw, ag=ag)
    return measure(Y, int(round(1.0/CFG['fs']/dt)), CFG['fs'])

def truth_data(theta_true, A, off=0.0, boundary=None, nbw=NBW, ag_fun=None, T=None):
    out = np.arange(_M['ndof'])
    return model_output(theta_true, A, out, off=off, boundary=boundary, nbw=nbw, dt=CFG['dt_true'], ag_fun=ag_fun, T=T)

def noise_sigma(Yclean, level=None):
    """Common (absolute) sensor noise floor: level x global rms of the clean response over all 12 channels."""
    level = CFG['noise'] if level is None else level
    return level*np.sqrt(np.mean(Yclean**2))*np.ones(Yclean.shape[0])

def jac_fd(f, theta, idx, h=1e-3):
    """Central finite-difference Jacobian of f(theta) (array output) w.r.t. theta[idx], flattened over output."""
    cols = []
    for k in idx:
        d = np.zeros_like(theta); d[k] = h
        cols.append(((f(theta+d)-f(theta-d))/(2*h)).ravel())
    return np.array(cols).T

def channel_info(theta, A, off=0.0, boundary=None, nbw=NBW, sig_level=None, Yclean=None):
    """Per-channel Fisher information matrices F_i (5x5) with sigma_i = noise level * rms(clean_i)."""
    out = np.arange(_M['ndof'])
    f = lambda th: model_output(th, A, out, off=off, boundary=boundary, nbw=nbw)
    y0 = f(theta)
    sig = noise_sigma(y0, sig_level)
    J = jac_fd(f, theta, range(5))                       # (12*nt) x 5
    nt = y0.shape[1]
    F = []
    for i in range(_M['ndof']):
        Ji = J[i*nt:(i+1)*nt, :]/sig[i]
        F.append(Ji.T@Ji)
    return np.array(F), sig, y0

def crlb(Fsum, reg=0.0):
    Fr = Fsum+reg*np.eye(Fsum.shape[0])
    ev = np.linalg.eigvalsh(Fr)
    C = np.linalg.pinv(Fr) if ev.min() <= 0 else np.linalg.inv(Fr)
    return np.sqrt(np.maximum(np.diag(C), 0)), ev

# ---------------------------------------------------------------- Levenberg-Marquardt (log-parameter space)
def lm_fit(resid, theta0, free, maxit=40, lam0=1e-2, h=1e-3, tol=1e-6, verbose=False):
    th = theta0.copy(); free = list(free)
    r = resid(th); cost = 0.5*r@r; lam = lam0; nsim = 1; it_used = 0
    for it in range(maxit):
        Jc = []
        for k in free:
            d = np.zeros_like(th); d[k] = h
            Jc.append((resid(th+d)-r)/h); nsim += 1
        J = np.array(Jc).T
        g = J.T@r; Hm = J.T@J
        improved = False
        for _ in range(8):
            step = np.linalg.solve(Hm+lam*np.diag(np.maximum(np.diag(Hm), 1e-12)), -g)
            step = np.clip(step, -1.0, 1.0)
            thn = th.copy(); thn[free] = np.clip(th[free]+step, LO[free], HI[free])
            rn = resid(thn); nsim += 1; cn = 0.5*rn@rn
            if cn < cost:
                rel = (cost-cn)/max(cost, 1e-30)
                th, r, cost = thn, rn, cn; lam = max(lam/3, 1e-9); improved = True; break
            lam *= 4
        it_used = it+1
        if verbose: print(it, cost, th)
        if not improved or rel < tol: break
    return th, cost, nsim, it_used
