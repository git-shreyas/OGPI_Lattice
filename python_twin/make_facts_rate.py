"""Collect every number the paper quotes from the mock-review analyses 1-2 into one file (no new computation beyond
min/max over the summaries).  Inputs: results_review/rate_summary.json (sum_rate.py), marginal_summary.json
(sum_marginal.py), mismatch_summary.json (compare_mismatch.py).  Run from python_twin/ -> results_review/rate_facts.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open('results_review/rate_summary.json')); M = json.load(open('results_review/marginal_summary.json'))
X = json.load(open('results_review/mismatch_summary.json')); A = R['aggregates']; F = {}
F['v0_over_deltay'] = R['rate_scale_v0_over_deltay']
ex = R['exponents']
F['exp_change_dt_to_dt2_rate_max'] = max(abs(e['change_dt_to_dt2_rate']) for e in ex if 'change_dt_to_dt2_rate' in e)
F['exp_change_dt2_to_dt4_rate_max'] = max(abs(e['change_dt2_to_dt4_rate']) for e in ex if 'change_dt2_to_dt4_rate' in e)
F['exp_change_exact_max'] = max(abs(e['change_exact']) for e in ex if 'change_exact' in e)
F['exp_change_dt_to_dt2_eps'] = {e['structure']+' '+e['law']: e.get('change_dt_to_dt2_eps') for e in ex}
F['exponents_table'] = {e['structure']+' '+e['law']: {k: e.get(k) for k in ('dt', 'dt2_eps', 'dt2_rate', 'dt4_rate', 'exact_dt', 'exact_dt2')} for e in ex}
F['ratio_at_rho0p1'] = {r['structure']+' '+r['law']: {k: v[0] for k, v in r.items() if isinstance(v, list) and k != 'rho'} for r in R['ratio']}
F['ratio_range_window'] = {r['structure']+' '+r['law']: {k: [min(v), max(v)] for k, v in r.items() if isinstance(v, list) and k != 'rho'} for r in R['ratio']}
F['bounds_factor'] = {'%s->%s %s' % (b['pair'][0], b['pair'][1], b['structure']): dict(stick=b['stick'], slip=b['slip']) for b in R['bounds']}
for p in (('dt', 'dt2_rate'), ('dt2_rate', 'dt4_rate')):
    st = [v for k, v in F['bounds_factor'].items() if k.startswith('%s->%s' % p)]
    F['bounds_factor_range_%s_%s' % p] = [min(min(b['stick'][0], b['slip'][0]) for b in st), max(max(b['stick'][1], b['slip'][1]) for b in st)]
F['maps_rhoF_max_abs'] = {k[len('maps_rhoF_max_abs_'):]: v for k, v in A.items() if k.startswith('maps_rhoF_max_abs_')}
F['tower_map_rhoF'] = R['tower_map_rho_F_tau0p03']
F['tower_map_rhoF_max_abs_dt_vs_dt2_rate'] = round(max(abs(v['dt2_rate']-v['dt']) for v in R['tower_map_rho_F_tau0p03'].values()), 3)
F['design_max_abs'] = {k[len('design_'):]: v for k, v in A.items() if k.startswith('design_') and not k.startswith('design_none')}
de = R['design_exponents']
F['design_q_p_max_abs_dt_vs_dt2_rate'] = dict(q=round(max(abs(e['dt2_rate']['q']-e['dt']['q']) for e in de), 2), p=round(max(abs(e['dt2_rate']['p']-e['dt']['p']) for e in de), 2),
                                             f=round(max(abs(e['dt2_rate']['f']-e['dt']['f']) for e in de), 3))
F['boundaries_max_abs'] = {k[len('boundaries_max_abs_'):]: v for k, v in A.items() if k.startswith('boundaries_max_abs_')}
F['brackets_max_abs_dt_vs_dt2_rate'] = round(max(abs(b['dt2_rate']['bracket_interp'][i]-b['dt']['bracket_interp'][i]) for b in R['boundaries'] for i in (0, 1)), 3)
F['cor2_within_0p10'] = {v: A['cor2_within_0p10_'+v] for v in ('dt', 'dt2_eps', 'dt2_rate')}
F['containment_same_dt_vs_dt2_rate'] = A['inside_dt'] == A['inside_dt2_rate']
F['mismatch'] = X
# marginal test (analysis 1)
def pick(sign, fac, st, law):
    return next((r for r in M if r['sign'] == sign and r['dtfac'] == fac and r['structure'] == st and r['law'] == law), None)
F['marginal'] = {}
for sign in ('exact', 'near1e-4', 'smooth'):
    for fac in (1.0, 0.5):
        for st in ('lattice', 'tower'):
            for law in ('BW m=2', 'BW m=4', 'Dahl m=1', 'Dahl i=2'):
                r = pick(sign, fac, st, law)
                if r is None: continue
                s = r['slope_w010']
                F['marginal']['%s dt*%g %s %s' % (sign, fac, st, law)] = dict(cond=s['sd_c'], kappa_known=s['sd_k'], marginal_resolved=s['sd_5_resolved_only'],
                    resolved_rho=s['resolved_rho'], max_spread_two_smallest_h=s['max_spread_small_pair'], max_spread_three_smallest_h=s['max_spread_3smallest'])
dahl_ex = [v['marginal_resolved'][0] for k, v in F['marginal'].items() if k.startswith('exact') and 'Dahl' in k and v['marginal_resolved']]
dahl_ne = [v['marginal_resolved'][0] for k, v in F['marginal'].items() if k.startswith('near1e-4') and 'Dahl' in k and v['marginal_resolved']]
dahl_sm = [v['marginal_resolved'][0] for k, v in F['marginal'].items() if k.startswith('smooth') and 'Dahl' in k and v['marginal_resolved']]
F['dahl_marginal_slope_range'] = {'exact': [min(dahl_ex), max(dahl_ex)], 'near_exact_eps1e-4': [min(dahl_ne), max(dahl_ne)], 'default_eps1e-3': [min(dahl_sm), max(dahl_sm)]}
bw = [v['max_spread_two_smallest_h'] for k, v in F['marginal'].items() if k.startswith('exact') and 'BW' in k]
F['bw_exact_max_spread_two_smallest_h'] = [min(bw), max(bw)]
json.dump(F, open('results_review/rate_facts.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in F.items() if k not in ('marginal', 'exponents_table', 'mismatch', 'ratio_range_window', 'bounds_factor')}, indent=1))
