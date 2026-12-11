"""Mock-review analysis 1: summarise run_marginal.py.  For each structure, law, sign model (exact eps 1e-6 / smoothed
eps 1e-3) and step (dt, dt/2):
  - FD resolution: spread max/min of sd_5 over the FD steps h at each rho; a level counts as resolved when the spread (h = 1e-3, 3e-4)
    over h in RES_H is at most RES_TOL;
  - slopes of log sd against log rho for the conditional (sd_c), kappa-known (sd_k) and marginal (sd_5) bounds on the
    stick windows [0.1, 0.35] and [0.05, 0.35] (and on the resolved levels only), with 2 standard errors, against -m and -2m;
  - slope of the smallest Fisher eigenvalue (prediction +4m) and of the 2x2 Schur structure.
Run from python_twin/:  python sum_marginal.py  -> results_review/marginal_summary.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
RES_H = ['0.001', '0.0003']; RES_TOL = 1.05; HREF = '0.001'   # resolved: the two smallest FD steps agree to 5%
FILES = {('exact', 1.0): '../tw_eps1e-6/results_review/marginal_%s_eps1e-06_dtfac1.json',
         ('exact', 0.5): '../tw_eps1e-6/results_review/marginal_%s_eps1e-06_dtfac0.5.json',
         ('smooth', 1.0): 'results_review/marginal_%s_eps0.001_dtfac1.json',
         ('near1e-4', 1.0): '../tw_eps1e-4/results_review/marginal_%s_eps0.0001_dtfac1.json',
         ('near1e-4', 0.5): '../tw_eps5e-5/results_review/marginal_%s_eps5e-05_dtfac0.5.json'}   # eps 5e-5 at dt/2 = same rate scale as 1e-4 at dt
NAME = {2.0: 'BW m=2', 4.0: 'BW m=4', -1.0: 'Dahl m=1', -2.0: 'Dahl i=2'}
def slope(x, y):
    if len(x) < 3: return None
    p, C = np.polyfit(np.log(x), np.log(y), 1, cov=True); return [round(float(p[0]), 3), round(float(2*np.sqrt(C[0, 0])), 3)]
out = []
for (sign, fac), pat in FILES.items():
    for st in ('lattice', 'tower'):
        if not os.path.exists(pat % st): print('missing', pat % st); continue
        D = json.load(open(pat % st))
        for law in sorted({r['law'] for r in D['results']}, reverse=True):
            x = sorted([r for r in D['results'] if r['law'] == law], key=lambda r: r['rho']); m = x[0]['m']
            rho = np.array([r['rho'] for r in x])
            sd = {k: np.array([r['by_h'][HREF][k] for r in x]) for k in ('sd_c', 'sd_k', 'sd_5')}
            spread = [max(r['by_h'][h]['sd_5'] for h in RES_H)/min(r['by_h'][h]['sd_5'] for h in RES_H) for r in x]
            spread_all = [max(v['sd_5'] for v in r['by_h'].values())/min(v['sd_5'] for v in r['by_h'].values()) for r in x]
            spread3 = [max(r['by_h'][h]['sd_5'] for h in ('0.003', '0.001', '0.0003'))/min(r['by_h'][h]['sd_5'] for h in ('0.003', '0.001', '0.0003')) for r in x]
            ok = np.array([s <= RES_TOL for s in spread])
            lmin = np.array([r['by_h'][HREF]['ev'][0] for r in x]); lmax = np.array([r['by_h'][HREF]['ev'][-1] for r in x])
            rec = dict(structure=st, law=NAME[law], m=m, sign=sign, dtfac=fac, rho=rho.tolist(),
                       sd_5=[float('%.4g' % v) for v in sd['sd_5']], sd_k=[float('%.4g' % v) for v in sd['sd_k']], sd_c=[float('%.4g' % v) for v in sd['sd_c']],
                       fd_spread_sd5=[round(s, 3) for s in spread], fd_spread_sd5_all_h=[round(s, 3) for s in spread_all], resolved=ok.tolist(), fd_spread_sd5_3smallest=[round(s, 3) for s in spread3],
                       sd5_over_sdk=[round(float(a/b), 3) for a, b in zip(sd['sd_5'], sd['sd_k'])])
            for wn, lo in (('w010', 0.1), ('w005', 0.05)):
                w = (rho >= lo-1e-9) & (rho <= 0.35+1e-9)
                rec['slope_'+wn] = {k: slope(rho[w], sd[k][w]) for k in sd}
                rec['slope_'+wn]['sd_5_resolved_only'] = slope(rho[w & ok], sd['sd_5'][w & ok])
                rec['slope_'+wn]['resolved_rho'] = rho[w & ok].tolist()
                rec['slope_'+wn]['max_spread_small_pair'] = round(float(max(np.array(spread)[w])), 3)
                rec['slope_'+wn]['max_spread_3smallest'] = round(float(max(np.array(spread3)[w])), 3)
                rec['slope_'+wn]['lambda_min'] = slope(rho[w], lmin[w]); rec['slope_'+wn]['lambda_max'] = slope(rho[w], lmax[w])
                rec['slope_'+wn]['sd_5_by_h'] = {h: slope(rho[w], np.array([r['by_h'][h]['sd_5'] for r in x])[w]) for h in x[0]['by_h']}
            rec['pred'] = dict(cond=-m, marg=-2*m, lam_min=4*m)
            out.append(rec)
json.dump(out, open('results_review/marginal_summary.json', 'w'), indent=1)
for r in out:
    s = r['slope_w010']
    print('%-7s %-9s %-8s f=%-4g c %s k %s 5 %s 5res %s on %s | pred -%d/-%d | maxspread pair %.3g 3h %.3g' % (
        r['structure'], r['law'], r['sign'], r['dtfac'], s['sd_c'], s['sd_k'], s['sd_5'], s['sd_5_resolved_only'], s['resolved_rho'],
        r['m'], 2*r['m'], s['max_spread_small_pair'], s['max_spread_3smallest']))
