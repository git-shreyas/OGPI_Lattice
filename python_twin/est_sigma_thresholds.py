"""Round-4 review: linearity-test boundaries with the noise level ESTIMATED from a noise-only segment.
With sigma known, c_lin = RSS/(N sigma^2) is chi2_{N-p}/N under H0 and the 1e-3 threshold is c* = chi2.ppf(0.999, N-p)/N
(1.070 lattice, 1.049 tower). With sigma^2 estimated from M noise-only samples (1-s pre-event segment, 5 channels, 200 Hz:
M = 1000), c_lin = (N-p)/N x F(N-p, M) under H0 and c_F = F.ppf(0.999, N-p, M) (N-p)/N.
Recomputed from stored results only (no new simulations):
  (a) observed detector boundary: rho at which the median stored c_lin (results_regime/lintest_*.json, sigma known) crosses
      c_F, log-log interpolation as in fig_theory.py. The estimated-sigma statistic is c_lin sigma^2/sigma_hat^2; its median
      factor is the median of M/chi2_M (1.0007 for M = 1000), so the crossing of the median is the boundary at which the
      detection probability is about one half;
  (b) predicted boundary rho_F^kappa(tau*) of Corollary 2 with tau* = 1/(m sqrt(N(c_F-1)+p)), kappa-known Fisher bound
      (results_theory/theoryB_*.json), as in fig_theory.py;
  (c) smallest detectable joint-to-joint COV of F_y (Proposition 4b, tower, layout T5) at c_F (theoryC_tower.json).
Run from python_twin/:  python est_sigma_thresholds.py  -> results_review/est_sigma_thresholds.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2, f as fdist
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); p = 3; MSEG = 1000; PFA = 1e-3
NAME = {2.0: 'BW m=2', 4.0: 'BW m=4', -1.0: 'Dahl m=1'}

def cross(c, thr):
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]:
            return float(np.exp(np.log(RH[i])+(np.log(thr)-np.log(c[i]))*(np.log(RH[i+1])-np.log(RH[i]))/(np.log(c[i+1])-np.log(c[i]))))

def rho_at(sd, tau):
    ls = np.log(sd)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]:
            return float(np.exp(np.log(RH[i])+(np.log(tau)-ls[i])*(np.log(RH[i+1])-np.log(RH[i]))/(ls[i+1]-ls[i])))

out = dict(M=MSEG, pfa=PFA, median_factor=float(np.median(MSEG/chi2.rvs(MSEG, size=200000, random_state=1))), rows=[])
for st in ('lattice', 'tower'):
    T3 = json.load(open('results_theory/theoryB_%s.json' % st)); L = json.load(open('results_regime/lintest_%s.json' % st))
    N = T3[0]['N']; cK = chi2.ppf(1-PFA, N-p)/N; cF = fdist.ppf(1-PFA, N-p, MSEG)*(N-p)/N
    out[st] = dict(N=N, c_known=float(cK), c_F=float(cF))
    print('%s: N = %d, threshold known sigma %.4f, estimated sigma (M = %d) %.4f' % (st, N, cK, MSEG, cF))
    for law in (2.0, 4.0, -1.0):
        x3 = [q for q in T3 if q['law'] == law]; m = x3[0]['m']
        obs = np.array([np.median([y['cost_floor'] for y in L if y['law'] == law and y['rho'] == r]) for r in RH])
        sdk = np.array([q['I_k']**-0.5 for q in x3])
        row = dict(structure=st, law=NAME[law], m=m)
        for tag, c in (('known', cK), ('F', cF), ('1.5', 1.5)):
            tau = 1/(m*np.sqrt(N*(c-1)+p))
            row['obs_'+tag] = cross(obs, c); row['pred_'+tag] = rho_at(sdk, tau); row['tau_'+tag] = float(tau)
        out['rows'].append(row)
        print('  %-8s observed boundary: known %s  F %s  1.5 %s | predicted: known %s  F %s  1.5 %s' % (
            NAME[law], *['%.3f' % row['obs_'+t] if row['obs_'+t] else ' n/a ' for t in ('known', 'F', '1.5')],
            *['%.3f' % row['pred_'+t] if row['pred_'+t] else ' n/a ' for t in ('known', 'F', '1.5')]))
# Proposition 4b: smallest detectable COV (tower, T5)
C = json.load(open('results_theory/theoryC_tower.json')); out['cov'] = []
for r in [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]:
    c = C[str(r)]; N = c['N']; rec = dict(rho=r)
    for tag, cs in (('known', chi2.ppf(1-PFA, N-1)/N), ('F', fdist.ppf(1-PFA, N-1, MSEG)*(N-1)/N), ('1.5', 1.5)):
        rec[tag] = float(np.sqrt(np.expm1(min((N*(cs-1)+1)/c['trG'], 50))))
    out['cov'].append(rec)
    print('  COV_min rho=%.2f: known %.2f%%  F %.2f%%  1.5 %.2f%%' % (r, 100*rec['known'], 100*rec['F'], 100*rec['1.5']))
json.dump(out, open('results_review/est_sigma_thresholds.json', 'w'), indent=1)
