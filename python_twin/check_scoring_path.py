"""Round-3 review: verification of the PINN scoring path (pinn_soft.sim_np / evaluate_sim, after the round-3 fix) against the
exact-operator fits of run_o4.py. The oracle's and the closure's identified parameters (rho = 2, five seeds) are scored through
the PINN path with the corresponding law; cost and held-out error must reproduce the values stored by run_o4.py."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import json, numpy as np
import pinn_soft as ps, og_exp_nn as ex
from og_nn import THETA_NOM
S5 = ps.S5; out = []
for r in json.load(open('results_o4_main.json')):
    if r['rho'] != 2.0 or r['method'] not in ('oracle', 'nn'): continue
    ps.LAW['mode'] = 'bw' if r['method'] == 'oracle' else 'nn'
    p = np.r_[THETA_NOM[3]+r['lnFy_err'], r['w'] if r['method'] == 'nn' else np.zeros(ps.NW)]
    rng = np.random.default_rng(1000+r['seed']); A = ex.amplitude(2.0); Yc = ex.truth_data(THETA_NOM, A); sig = ex.noise_sigma(Yc)
    Yd = (Yc+sig[:, None]*rng.standard_normal(Yc.shape))[S5]
    cf = float((((ps.sim_np(p, A, S5)-Yd)/sig[S5][:, None])**2).mean()); ev = ps.evaluate_sim(p, 2.0)
    rec = dict(method=r['method'], seed=r['seed'], cost_stored=r['cost']/r['cost_floor'], cost_pinnpath=cf, ho_stored=r['heldout'], ho_pinnpath=ev['heldout'])
    out.append(rec); print(rec, flush=True)
json.dump(out, open('results_review/check_scoring_path.json', 'w'))
