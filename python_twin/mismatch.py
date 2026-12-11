"""Mock-review analysis 2, built-in data-model mismatch: the learning studies generate data at dt_true = dt_fit/2 with the
same eps, i.e. with twice the fit's sign rate scale v0 = eps*delta_y/dt.  Saves the noise-free lattice responses
(all channels) of the identification model (dt_fit) and the data model (dt_true) for the directory's EPS_S, so that
compare_mismatch.py can split the mismatch into a step part (data eps = eps/2, same v0) and a rate-scale part.
Run from python_twin/ and from ../tw_eps5e-4/:  python mismatch.py -> results_review/mismatch_eps<EPS_S>.npz"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, og_nn, og_exp_nn as ex
from og_nn import THETA_NOM
out = {}
for law in (2.0, -1.0):
    for rho in (0.1, 0.5, 2.0, 5.0):
        A = ex.amplitude(rho); L = np.array([law])
        out['fit_%g_%g' % (law, rho)] = ex.model_output(THETA_NOM, A, np.arange(ex._M['ndof']), nbw=L)
        out['data_%g_%g' % (law, rho)] = ex.truth_data(THETA_NOM, A, nbw=L)
np.savez('results_review/mismatch_eps%g.npz' % og_nn.EPS_S, **out)
print('saved', og_nn.EPS_S)
