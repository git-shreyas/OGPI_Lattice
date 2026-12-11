"""Summary of the flexible parametric baselines (run_closure_baseline.py) against the neural closure on the same data.
Closure records: Bouc-Wen n = 2 from results_o4_main.json with the restarts of results_review/o4_lattice_restart.json and the
Laplace sd of results_review/laplace_closure.json; the other truths from results_review/closure_laws.json and, for the round-5
truths outside both parametric families (mix14, tc24), results_review/closure_laws2_*.json.
Per truth, rho and method: number failed (cost > 1.5 x floor), median and range of cost/floor, median ln F_y error (signed) and
median |error|, max |error| over the passed fits, median held-out and twice-amplitude errors, median max |h_fit - h_true| on the
visited z-range (larger of the two branches), Laplace coverage of ln F_y over the passed fits.
usage (from python_twin/): python sum_closure_baseline.py -> results_review/closure_baseline_summary.json and printed table"""
import os, json, glob, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from og_nn import hlaw
from run_closure_more import LAWS, ZG, visited_z

B = []
for f in sorted(glob.glob('results_review/closure_baseline*.json')):
    if 'smoke' in f or 'summary' in f: continue
    B += json.load(open(f))['runs']
seen = set(); BB = []
for r in B:
    k = (r['truth'], r['rho'], r['seed'], r['method'])
    if k not in seen: seen.add(k); BB.append(r)
B = BB

def h_err(w, truth, rho, _c={}):
    if (truth, rho) not in _c: _c[(truth, rho)] = visited_z(rho, truth)
    vis = _c[(truth, rho)]; P = np.r_[0.0, w]; e = []
    for s in ('1', '-1'):
        hf = np.array([hlaw(float(s), z, 1.0, P)[0] for z in ZG]); ht = np.array([hlaw(float(s), z, 1.0, LAWS[truth])[0] for z in ZG])
        ins = (ZG >= vis['lo'][s]) & (ZG <= vis['hi'][s]); e.append(np.abs(hf-ht)[ins].max())
    return float(max(e))

C = []
RS = {(x['rho'], x['seed']): x for x in json.load(open('results_review/o4_lattice_restart.json'))}
LP = {(x['rho'], x['seed']): x for x in json.load(open('results_review/laplace_closure.json'))['runs']}
for x in json.load(open('results_o4_main.json')):
    if x['method'] != 'nn': continue
    x = RS.get((x['rho'], x['seed']), x); lp = LP.get((x['rho'], x['seed']))
    C.append(dict(truth='bw2', rho=x['rho'], seed=x['seed'], method='closure', cost_floor=x['cost']/x['cost_floor'], lnFy_err=x['lnFy_err'],
                  heldout=x['heldout'], x2amp=x['x2amp'], h_err=h_err(x['w'], 'bw2', x['rho']),
                  cover_lnFy=None if lp is None else bool(abs(x['lnFy_err']) < 1.96*lp['sd_lnFy'])))
LAWRUNS = json.load(open('results_review/closure_laws.json'))['runs']
for f in sorted(glob.glob('results_review/closure_laws2_*.json')):        # truths outside both parametric families
    if 'smoke' not in f: LAWRUNS += json.load(open(f))['runs']
for x in LAWRUNS:
    if x['method'] != 'nn': continue
    C.append(dict(truth=x['truth'], rho=x['rho'], seed=x['seed'], method='closure', cost_floor=x['cost_floor'], lnFy_err=x['lnFy_err'],
                  heldout=x['heldout'], x2amp=x['x2amp'], h_err=max(x['band'][s]['err_in_max'] for s in ('1', '-1')), cover_lnFy=x['cover_lnFy']))
for r in B: r['h_err'] = max(v for v in r['h_err_in_max'].values() if v is not None)

def summ(rs):
    c = np.array([r['cost_floor'] for r in rs]); e = np.array([r['lnFy_err'] for r in rs]); ok = c <= 1.5
    cov = [r['cover_lnFy'] for r in rs if r['cost_floor'] <= 1.5 and r.get('cover_lnFy') is not None]
    return dict(n=len(rs), failed=int((~ok).sum()), cost_med=float(np.median(c)), cost_min=float(c.min()), cost_max=float(c.max()),
                err_med=float(np.median(e)), abserr_med=float(np.median(np.abs(e))), abserr_max_passed=float(np.abs(e[ok]).max()) if ok.any() else None,
                err_min_passed=float(e[ok].min()) if ok.any() else None, err_max_passed=float(e[ok].max()) if ok.any() else None,
                heldout_med=float(np.median([r['heldout'] for r in rs])), x2amp_med=float(np.median([r['x2amp'] for r in rs])),
                herr_med=float(np.median([r['h_err'] for r in rs])), cover=f'{sum(cov)}/{len(cov)}' if cov else None,
                shapes=[r.get('shape') for r in rs])

out = {}
print('%-6s %4s %-8s %6s %18s %9s %9s %9s %9s %9s %7s %6s' % ('truth', 'rho', 'method', 'failed', 'cost/floor med[min-max]', 'err med', '|err|maxP', 'heldout', 'x2amp', 'h err', 'cover', 'shape'))
for truth in ('bw2', 'bw1', 'bw4', 'asym', 'dahl2', 'mix14', 'tc24'):
    for rho in (0.5, 2.0, 5.0):
        for method in ('closure', 'gbw', 'gdahl'):
            rs = [r for r in (C if method == 'closure' else B) if r['truth'] == truth and r['rho'] == rho and r['method'] == method]
            if not rs: continue
            s = summ(rs); out['%s|%g|%s' % (truth, rho, method)] = s
            sh = '' if method == 'closure' else ' '.join('%s~%.2f' % (k, np.median([x[k] for x in s['shapes']])) for k in s['shapes'][0])
            print('%-6s %4g %-8s %3d/%-2d %6.3f [%.2f-%.2f] %+9.2e %9.2e %9.2e %9.2e %9.2e %7s %s' % (
                truth, rho, method, s['failed'], s['n'], s['cost_med'], s['cost_min'], s['cost_max'], s['err_med'],
                s['abserr_max_passed'] if s['abserr_max_passed'] is not None else float('nan'), s['heldout_med'], s['x2amp_med'], s['herr_med'], s['cover'], sh))
json.dump(out, open('results_review/closure_baseline_summary.json', 'w'), indent=1)

# ---- aggregates quoted in the text (slip regime = rho 2 and 5; in-family = gBW on Bouc-Wen truths, gDahl on Dahl i = 2)
BWT = ('bw2', 'bw1', 'bw4', 'asym'); SLIP = (2.0, 5.0)
def agg(method, truths, rhos, src):
    rs = [r for r in src if r['method'] == method and r['truth'] in truths and r['rho'] in rhos]
    ok = [r for r in rs if r['cost_floor'] <= 1.5]; cov = [r for r in ok if r.get('cover_lnFy') is not None]
    return dict(n=len(rs), passed=len(ok), absmax_passed=max(abs(r['lnFy_err']) for r in ok) if ok else None,
                covered=sum(bool(r['cover_lnFy']) for r in cov), n_cov=len(cov),
                cost_min=min(r['cost_floor'] for r in rs), cost_max=max(r['cost_floor'] for r in rs))
A = {'gbw_inBW_slip': agg('gbw', BWT, SLIP, B), 'closure_BW_slip': agg('closure', BWT, SLIP, C), 'gdahl_inDahl_slip': agg('gdahl', ('dahl2',), SLIP, B),
     'closure_Dahl_slip': agg('closure', ('dahl2',), SLIP, C), 'gdahl_onBW_slip': agg('gdahl', BWT, SLIP, B), 'gbw_onDahl_slip': agg('gbw', ('dahl2',), SLIP, B),
     'gbw_inBW_rho2': agg('gbw', BWT, (2.0,), B), 'gbw_inBW_rho5': agg('gbw', BWT, (5.0,), B),
     'gdahl_onBW_stick': agg('gdahl', ('bw2', 'bw4', 'asym'), (0.5,), B), 'gdahl_onBW1_stick': agg('gdahl', ('bw1',), (0.5,), B),
     'gbw_onDahl_stick': agg('gbw', ('dahl2',), (0.5,), B), 'gbw_inBW_stick': agg('gbw', BWT, (0.5,), B), 'closure_BW_stick': agg('closure', BWT, (0.5,), C)}
# wrong-family stick fits that passed: signed ln F_y error range
ps = [r['lnFy_err'] for r in B if r['method'] == 'gdahl' and r['truth'] in BWT and r['rho'] == 0.5 and r['cost_floor'] <= 1.5]
A['gdahl_onBW_stick_passed_err_range'] = [min(ps), max(ps)] if ps else None
# per data set in the slip regime: does exactly the true family pass?
sel = []
for t in BWT+('dahl2',):
    for rho in SLIP:
        for sd in range(5):
            p = {m: [r for r in B if r['truth'] == t and r['rho'] == rho and r['seed'] == sd and r['method'] == m][0]['cost_floor'] <= 1.5 for m in ('gbw', 'gdahl')}
            sel.append(p['gbw'] != p['gdahl'] and p['gbw'] == (t != 'dahl2'))
A['slip_datasets_only_true_family_passes'] = [sum(sel), len(sel)]
for k, v in A.items(): print(k, v)
json.dump(dict(cells=out, aggregates=A), open('results_review/closure_baseline_summary.json', 'w'), indent=1)

# ---- shape-parameter deviations of in-family slip-regime fits (median over five realisations per truth and rho, then the largest)
TRUE = {'bw2': dict(n=2.0, beta=0.5), 'bw1': dict(n=1.0, beta=0.5), 'bw4': dict(n=4.0, beta=0.5), 'asym': dict(n=2.0, beta=0.75), 'dahl2': dict(i=2.0)}
dev = {}
for t in BWT+('dahl2',):
    m = 'gdahl' if t == 'dahl2' else 'gbw'
    for k, v in TRUE[t].items():
        for rho in SLIP:
            x = np.median([r['shape'][k] for r in B if r['truth'] == t and r['rho'] == rho and r['method'] == m])
            dev[k] = max(dev.get(k, 0.0), abs(x-v))
A['slip_infamily_max_median_shape_dev'] = dev; print('shape dev', dev)
json.dump(dict(cells=out, aggregates=A), open('results_review/closure_baseline_summary.json', 'w'), indent=1)

# ---- cell-wise comparison, slip regime, right family vs closure (median |ln F_y error|, median law error, median held-out error)
cmpc = dict(cells=0, gbw_abserr_larger=0, gbw_herr_smaller=0, gbw_heldout_larger=0)
for t in BWT:
    for rho in SLIP:
        a = out['%s|%g|gbw' % (t, rho)]; c = out['%s|%g|closure' % (t, rho)]; cmpc['cells'] += 1
        cmpc['gbw_abserr_larger'] += a['abserr_med'] > c['abserr_med']; cmpc['gbw_herr_smaller'] += a['herr_med'] < c['herr_med']
        cmpc['gbw_heldout_larger'] += a['heldout_med'] > c['heldout_med']
A['slip_bw_cellwise_gbw_vs_closure'] = cmpc; print('cellwise', cmpc)
d0 = out['dahl2|0.5|gdahl']; c0 = out['dahl2|0.5|closure']
A['dahl2_stick_gdahl_vs_closure'] = dict(gdahl_abserr_med=d0['abserr_med'], closure_abserr_med=c0['abserr_med'], gdahl_herr=d0['herr_med'], closure_herr=c0['herr_med'])
print('dahl2 stick', A['dahl2_stick_gdahl_vs_closure'])
json.dump(dict(cells=out, aggregates=A), open('results_review/closure_baseline_summary.json', 'w'), indent=1)

# ---- truths inside the closure's family but outside both parametric families (mix14, tc24)
OUTF = ('mix14', 'tc24')
for t in OUTF:
    for rg, rhos in (('slip', SLIP), ('stick', (0.5,))):
        for m in ('closure', 'gbw', 'gdahl'):
            src = C if m == 'closure' else B
            if any(r['truth'] == t and r['method'] == m for r in src): A['%s_%s_%s' % (t, m, rg)] = agg(m, (t,), rhos, src)
for k, v in A.items():
    if k.startswith(OUTF): print(k, v)
json.dump(dict(cells=out, aggregates=A), open('results_review/closure_baseline_summary.json', 'w'), indent=1)

# ---- per slip-regime data set, outside both families: is the closure's cost the lowest, and by how much?
cmp2 = {}
for t in OUTF:
    lo = 0; n = 0; ratio = []; hr = []
    for rho in SLIP:
        for sd in range(5):
            c = [r for r in C if r['truth'] == t and r['rho'] == rho and r['seed'] == sd][0]
            g = [r for r in B if r['truth'] == t and r['rho'] == rho and r['seed'] == sd and r['method'] == 'gbw'][0]
            d = [r for r in B if r['truth'] == t and r['rho'] == rho and r['seed'] == sd and r['method'] == 'gdahl'][0]
            n += 1; lo += c['cost_floor'] < min(g['cost_floor'], d['cost_floor'])
            ratio.append(g['cost_floor']/c['cost_floor']); hr.append(g['heldout']/c['heldout'])
    cmp2[t] = dict(n=n, closure_lowest=lo, gbw_over_closure_cost=[min(ratio), max(ratio)], gbw_over_closure_heldout=[min(hr), float(np.median(hr)), max(hr)])
gp = [r for r in B if r['truth'] in OUTF and r['rho'] in SLIP and r['method'] == 'gbw']
cmp2['gbw_slip_passed'] = [sum(r['cost_floor'] <= 1.5 for r in gp), len(gp)]
cmp2['gbw_slip_passed_covered'] = [sum(bool(r['cover_lnFy']) for r in gp if r['cost_floor'] <= 1.5), sum(r['cost_floor'] <= 1.5 for r in gp)]
cp = [r for r in C if r['truth'] in OUTF and r['rho'] in SLIP]
cmp2['closure_slip_covered'] = [sum(bool(r['cover_lnFy']) for r in cp if r['cost_floor'] <= 1.5), sum(r['cost_floor'] <= 1.5 for r in cp)]
A['outside_both_slip_comparison'] = cmp2; print('outside both', cmp2)
json.dump(dict(cells=out, aggregates=A), open('results_review/closure_baseline_summary.json', 'w'), indent=1)
