"""Round-2 review correction. pinn_soft.sim_np always re-simulates with the neural closure, nbw=[0, w]; for PINN runs in which the
true Bouc-Wen law was given (law='bw'), w holds the untrained random starting weights, so those runs were scored with a near-Dahl law.
This script re-scores every true-law PINN run with the Bouc-Wen law (nbw=[2.0]) and also reproduces the stored (closure) scores."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import json, numpy as np
import og_exp_nn as ex
from og_nn import THETA_NOM
S5 = [0, 4, 8, 10, 6]; ALL = list(range(12)); OFF_H = 0.37
FILES = ['pinn_oracle100_s0', 'pinn2_causal100_truelaw_s0', 'pinn3_lra_truelaw_s0', 'pinn4_truelaw_rho2_a', 'pinn4_truelaw_rho2_b',
         'pinn4_truelaw_fyscaled_rho2', 'pinn4_truelaw_fyscaled_rho2_s1', 'pinn4_truelaw_fyscaled_rho2_s2',
         'pinn4_truelaw_eps0.1_rho2', 'pinn4_truelaw_eps1_rho2']
def score(lnFy, nbw, rho, seed):
    th = THETA_NOM.copy(); th[3] = lnFy
    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    Ys = ex.model_output(th, A, S5, nbw=nbw); cf = float((((Ys-Yd)/sig[S5][:, None])**2).mean())
    out = dict(cost_floor=cf)
    for tag, mult in (('heldout', 1.0), ('x2amp', 2.0)):
        Ah = ex.amplitude(rho, OFF_H)*mult; Yt = ex.truth_data(THETA_NOM, Ah, off=OFF_H); Yp = ex.model_output(th, Ah, ALL, off=OFF_H, nbw=nbw)
        out[tag] = float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt))
    return out
res = []
for f in FILES:
    for r in json.load(open('results_softpinn/%s.json' % f)):
        lnFy = THETA_NOM[3]+r['lnFy_err']
        bw = score(lnFy, np.array([2.0]), r['rho'], r['seed'])
        old = score(lnFy, np.r_[0.0, np.array(r['w'][:25])], r['rho'], r['seed'])
        rec = dict(file=f, method=r['method'], rho=r['rho'], seed=r['seed'], lnFy_err=r['lnFy_err'],
                   stored=dict(cost_floor=r['cost']/r['cost_floor'], heldout=r['heldout'], x2amp=r['x2amp']), closure_repro=old, bw=bw)
        res.append(rec)
        print('%-32s s%d lnFy %+.4f | stored cost %.1f ho %.3g | repro %.1f %.3g | BW law: cost %.2f ho %.3g x2 %.3g' % (
            f, r['seed'], r['lnFy_err'], rec['stored']['cost_floor'], r['heldout'], old['cost_floor'], old['heldout'], bw['cost_floor'], bw['heldout'], bw['x2amp']), flush=True)
json.dump(res, open('results_review/reeval_truelaw.json', 'w'), indent=1)
