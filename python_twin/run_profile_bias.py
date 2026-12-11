"""A4 check: systematic bias of ln F_y from the time-step mismatch (data at dt_true, model at dt_fit), noise-free.
For each boundary case of run_profile3.py: maximum-likelihood fit of all five log-parameters to the NOISE-FREE data, from the truth
(the residual is scaled by the same sigma as in the noisy studies). The fitted ln F_y minus the truth is the discretisation bias b,
to be compared with the mean MLE error over the four noise realisations and with the Cramer-Rao sd.
Run from python_twin/:  python run_profile_bias.py  -> results_review/profile_bias.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, multiprocessing as mp
import og_exp_nn as ex
from og_nn import THETA_NOM
from run_profile import S5, LAWS, law_arg
CASES = [('BW n=2', 0.75), ('BW n=2', 1.0), ('Dahl i=1', 0.5), ('Dahl i=1', 0.75), ('Dahl i=1', 1.0)]

def task(c):
    law, rho = c; nbw = law_arg(LAWS[law]); A = ex.amplitude(rho)
    Yc = ex.truth_data(THETA_NOM, A, nbw=nbw); sig = ex.noise_sigma(Yc); Yd = Yc[S5]
    def resid(th): return ((ex.model_output(th, A, S5, nbw=nbw)-Yd)/sig[S5][:, None]).ravel()
    th, cst, _, _ = ex.lm_fit(resid, THETA_NOM.copy(), [0, 1, 2, 3, 4], maxit=60)
    th, cst, _, _ = ex.lm_fit(resid, th, [0, 1, 2, 3, 4], maxit=40)
    return dict(law=law, rho=rho, bias=float(th[3]-THETA_NOM[3]), cost=float(cst), theta_err=(th-THETA_NOM).tolist())

if __name__ == '__main__':
    with mp.Pool(5) as p: R = p.map(task, CASES)
    D = json.load(open('results_review/profile_lnFy_v3.json')); CRB = {(c['law'], c['rho']): c['sd_marg'] for c in D['crb']}
    for r in R:
        E = [x['lnFy_hat_err'] for x in D['runs'] if x['law'] == r['law'] and x['rho'] == r['rho']]
        r['mean_err_noisy'] = float(np.mean(E)); r['sd_cr'] = CRB[(r['law'], r['rho'])]
        print('%-9s rho=%.2f  bias (noise-free) %+.4f = %+.2f sd_CR | mean noisy error %+.4f | noise-free cost %.3f'
              % (r['law'], r['rho'], r['bias'], r['bias']/r['sd_cr'], r['mean_err_noisy'], r['cost']), flush=True)
    json.dump(R, open('results_review/profile_bias.json', 'w'), indent=1)
    print('ALLDONE')

# coverage of the noise-free limit (pseudo-true value truth + b) by the 95% profile intervals, Delta chi2 interpolated
# linearly on the profile grid (spacing at most half a Cramer-Rao sd near the minimum); appended to the same json
def pseudo_true_coverage():
    from og_nn import THETA_NOM as TN
    D = json.load(open('results_review/profile_lnFy_v3.json')); B = {(r['law'], r['rho']): r for r in json.load(open('results_review/profile_bias.json'))}
    out = []
    for r in D['runs']:
        psi = np.array([p['psi'] for p in r['profile']]); dc = np.array([p['dchi2'] for p in r['profile']])
        b = B[(r['law'], r['rho'])]['bias']; dpt = float(np.interp(TN[3]+b, psi, dc))
        out.append(dict(law=r['law'], rho=r['rho'], seed=r['seed'], dchi2_truth=r['dchi2_truth'], dchi2_pseudo=dpt))
    for law, rho in CASES:
        S = [o for o in out if o['law'] == law and o['rho'] == rho]
        print('%-9s rho=%.2f  dchi2 at truth %s | at noise-free limit %s' % (law, rho, ', '.join('%.2f' % o['dchi2_truth'] for o in S),
              ', '.join('%.2f' % o['dchi2_pseudo'] for o in S)))
    print('covered: truth %d/%d, noise-free limit %d/%d' % (sum(o['dchi2_truth'] < 3.841 for o in out), len(out), sum(o['dchi2_pseudo'] < 3.841 for o in out), len(out)))
    json.dump(out, open('results_review/profile_pseudo_coverage.json', 'w'), indent=1)
