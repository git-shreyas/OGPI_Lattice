"""Builds Table tab:closure2 (closure outside its nominal setting) from results_review/o4_*.json. Medians and ranges over seeds."""
import json, os, numpy as np
D = 'results_review/'
def load(st): return json.load(open(D+'o4_%s.json' % st)) if os.path.exists(D+'o4_%s.json' % st) else []
def e(x): m, ex_ = ('%.1e' % x).split('e'); return r'$%s\times10^{%d}$' % (m, int(ex_))
def fmt(v, kind):
    v = np.array(v); md = np.median(v)
    if kind == 'sci': return e(md) if v.max()/v.min() < 1.3 else r'%s [%.2g--%.2g]' % (e(md), v.min(), v.max())
    if kind == 'pm0': return '$%+.3f$' % md
    if kind == 'sci0': return e(md)
    if kind == 'f2': return '%.2f' % md if v.max()-v.min() < 0.01 else '%.2f [%.2f--%.2f]' % (md, v.min(), v.max())
    if kind == 'pm': return '$%+.3f$' % md if v.max()-v.min() < 0.002 else '$%+.3f$ [$%+.3f$, $%+.3f$]' % (md, v.min(), v.max())
    if kind == 'c': return '%.3g' % md if v.max()/max(v.min(), 1e-9) < 1.05 else '%.3g [%.3g--%.3g]' % (md, v.min(), v.max())
NAMES = {'oracle': 'Oracle', 'bw': 'Bouc--Wen', 'dahl': 'Dahl', 'nn': 'Closure',
         'oracle_lin': r'Oracle, linear free', 'nn_lin': r'Closure, linear free'}
BLOCK = [('pinch', 2.0, 'Pinched law'), ('pinch', 5.0, 'Pinched law'), ('perturb', 2.0, r'Member stiffness errors'),
         ('perturblin', 2.0, r'Member stiffness errors'), ('perturblin_st', 2.0, r'Member stiffness errors'),
         ('jointlin', 2.0, 'Nominal'), ('jointlin_st', 2.0, 'Nominal')]
rows = []
for st, rho, lab in BLOCK:
    R = [r for r in load(st) if r['rho'] == rho]
    for m in dict.fromkeys(r['method'] for r in R):
        v = [r for r in R if r['method'] == m]
        nm = NAMES[m] + (', staged' if st.endswith('_st') else '')
        rows.append('%s & %g & %s & %s & %s & %s & %s\\\\' % (lab, rho, nm, fmt([r['cost_floor'] for r in v], 'c'),
                    fmt([r['lnFy_err'] for r in v], 'pm0'), fmt([r['heldout'] for r in v], 'sci'), fmt([r['x2amp'] for r in v], 'sci0')))
    rows.append('\\midrule')
print('\n'.join(rows[:-1]))
for st in ('perturblin', 'jointlin', 'perturblin_st', 'jointlin_st'):
    for r in load(st):
        if 'lin_err' in r: print('%', st, r['method'], r['seed'], 'lin_err', np.round(r['lin_err'], 4))
