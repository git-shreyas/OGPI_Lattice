"""Split the built-in data-model mismatch of the learning studies (data at dt/2 with the same eps, i.e. twice the fit's
sign rate scale) into a step part and a rate-scale part.  Inputs from mismatch.py run in python_twin (eps 1e-3) and
../tw_eps5e-4 (eps 5e-4).  Relative rms over the layout channels [0, 4, 8, 10, 6], noise-free lattice responses.
Run from python_twin/:  python compare_mismatch.py -> results_review/mismatch_summary.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
a = np.load('results_review/mismatch_eps0.001.npz'); b = np.load('../tw_eps5e-4/results_review/mismatch_eps0.0005.npz')
LAY = [0, 4, 8, 10, 6]; out = []
for law, nm in ((2.0, 'BW m=2'), (-1.0, 'Dahl m=1')):
    for rho in (0.1, 0.5, 2.0, 5.0):
        k = '%g_%g' % (law, rho); f = a['fit_'+k][LAY]; d1 = a['data_'+k][LAY]; d2 = b['data_'+k][LAY]
        r = lambda x: float(np.sqrt(np.mean(x**2))/np.sqrt(np.mean(f**2)))
        out.append(dict(law=nm, rho=rho, paper_data=round(r(d1-f), 5), step_only_same_v0=round(r(d2-f), 5), rate_scale_only=round(r(d1-d2), 5)))
json.dump(out, open('results_review/mismatch_summary.json', 'w'), indent=1)
for o in out: print(o)
