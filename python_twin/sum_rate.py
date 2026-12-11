"""Mock-review analysis 2: is the step-based sign smoothing the cause of the time-step dependence?
The sign is smoothed as s/sqrt(s^2+eps^2) with s the joint increment per step / delta_y, i.e. as a rate-regularised sign
with rate scale v0 = eps*delta_y/dt.  The round-5 half-step check (results_review/dthalf_*) kept eps = 1e-3, so it halved the
step AND halved v0.  Here the step is refined at FIXED v0 (eps scaled with dt):
  dt        eps 1e-3,  stored results (results_theory, o2_map.json, results_tower, results_regime)
  dt2_eps   dt/2, eps 1e-3 (round-5 check, results_review/dthalf_*)
  dt2_rate  dt/2, eps 5e-4   (../tw_eps5e-4/results_review/dthalf_*)
  dt4_rate  dt/4, eps 2.5e-4 (../tw_eps2.5e-4/results_review/dthalf_*_dtfac0.25; stick quantities and lattice maps only:
            no linearity test, no tower map, hence no design table)
  exact_dt, exact_dt2: eps 1e-6 (exact sign) at dt (results_theory/theoryB_*_eps1e-6) and dt/2 (../tw_eps1e-6/results_review)
Same interpolation helpers as sum_dt_half.py; design table by design_rule.py on each variant's maps.
Run from python_twin/:  python sum_rate.py  -> results_review/rate_summary.json"""
import os, json, contextlib, io, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); P = 3; PFA = 1e-3
NAME = {2.0: 'BW m=2', 4.0: 'BW m=4', -1.0: 'Dahl m=1', -2.0: 'Dahl i=2'}
ld = lambda f: json.load(open(f))
R5, R25, RX = '../tw_eps5e-4/results_review/', '../tw_eps2.5e-4/results_review/', '../tw_eps1e-6/results_review/'
TB = {'dt': lambda st: ld('results_theory/theoryB_%s.json' % st),
      'dt2_eps': lambda st: ld('results_review/dthalf_theoryB_%s.json' % st)['results'],
      'dt2_rate': lambda st: ld(R5+'dthalf_theoryB_%s.json' % st)['results'],
      'dt4_rate': lambda st: ld(R25+'dthalf_theoryB_%s_dtfac0.25.json' % st)['results'],
      'exact_dt': lambda st: ld('results_theory/theoryB_%s_eps1e-6.json' % st),
      'exact_dt2': lambda st: ld(RX+'dthalf_theoryB_%s.json' % st)['results']}
MAPF = {'dt2_eps': 'results_review/dthalf_map.json', 'dt2_rate': R5+'dthalf_map.json', 'dt4_rate': R25+'dthalf_map_dtfac0.25.json'}
TWF = {'dt2_eps': 'results_review/dthalf_towermap.json', 'dt2_rate': R5+'dthalf_towermap.json'}
LIN = {'dt': lambda st: ld('results_regime/lintest_%s.json' % st), 'dt2_eps': lambda st: ld('results_review/dthalf_lintest_%s.json' % st)['results'],
       'dt2_rate': lambda st: ld(R5+'dthalf_lintest_%s.json' % st)['results']}

def cross(c, thr):
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]:
            return float(np.exp(np.log(RH[i])+(np.log(thr)-np.log(c[i]))*(np.log(RH[i+1])-np.log(RH[i]))/(np.log(c[i+1])-np.log(c[i]))))
def rho_at(sd, tau, rh=RH):
    ls = np.log(sd)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]:
            return float(np.exp(np.log(rh[i])+(np.log(tau)-ls[i])*(np.log(rh[i+1])-np.log(rh[i]))/(ls[i+1]-ls[i])))
def rho_grid(sd, tau, rh=RH):
    i = next((k for k, v in enumerate(sd) if v < tau), None)
    return None if i is None else (float(rh[0]) if i == 0 else float(np.sqrt(rh[i-1]*rh[i])))
def slope(rh, sd):
    p, C = np.polyfit(np.log(rh), np.log(sd), 1, cov=True); return float(p[0]), float(np.sqrt(C[0, 0]))
def rnd(x, k=4): return None if x is None else round(float(x), k)
def srt(B, law): return sorted([q for q in B if q['law'] == law], key=lambda q: q['rho'])

out = dict(variants=dict(dt='dt, eps 1e-3 (paper)', dt2_eps='dt/2, eps 1e-3', dt2_rate='dt/2, eps 5e-4 (same rate scale)',
                         dt4_rate='dt/4, eps 2.5e-4 (same rate scale)', exact_dt='dt, exact sign', exact_dt2='dt/2, exact sign'),
           rate_scale_v0_over_deltay=dict(lattice=1e-3/0.000625, tower=1e-3/0.001))
# ---------------- 1. stick exponents and m^2 lambda/I_kappa for every variant ---------------------------------------
out['exponents'] = []; out['ratio'] = []
for st in ('lattice', 'tower'):
    for law in (2.0, 4.0, -1.0, -2.0):
        e = dict(structure=st, law=NAME[law]); r = dict(structure=st, law=NAME[law])
        for v, f in TB.items():
            x = srt(f(st), law)
            if not x: continue
            rh = np.array([q['rho'] for q in x]); w = rh <= 0.75
            s, se = slope(rh[w], np.array([q['I_c']**-0.5 for q in x])[w])
            e[v] = [rnd(s, 3), rnd(2*se, 3)]; r[v] = [rnd(q['ratio'], 3) for q in x if q['rho'] <= 0.75]
        if len(e) > 2: out['exponents'].append(e); out['ratio'].append(r)
# successive changes of the exponent at fixed rate scale: dt -> dt/2 -> dt/4 (order estimate log2(d1/d2) when same sign)
for e in out['exponents']:
    if all(k in e for k in ('dt', 'dt2_rate', 'dt4_rate')):
        d1 = e['dt2_rate'][0]-e['dt'][0]; d2 = e['dt4_rate'][0]-e['dt2_rate'][0]
        e['change_dt_to_dt2_rate'] = rnd(d1, 3); e['change_dt2_to_dt4_rate'] = rnd(d2, 3)
        e['change_dt_to_dt2_eps'] = rnd(e['dt2_eps'][0]-e['dt'][0], 3) if 'dt2_eps' in e else None
    if 'exact_dt' in e and 'exact_dt2' in e: e['change_exact'] = rnd(e['exact_dt2'][0]-e['exact_dt'][0], 3)
# ---------------- 2. bounds: ratio refined/coarse of sd_c, sd_k, sd_5 (stick rho<=0.75, slip rho>=1) ----------------
PAIRS = [('dt', 'dt2_eps'), ('dt', 'dt2_rate'), ('dt2_rate', 'dt4_rate'), ('exact_dt', 'exact_dt2')]
out['bounds'] = []
for a, b in PAIRS:
    for st in ('lattice', 'tower'):
        rec = dict(pair=[a, b], structure=st)
        for win, sel in (('stick', lambda r: r <= 0.75), ('slip', lambda r: r >= 1.0)):
            rat = []
            for law in (2.0, 4.0, -1.0, -2.0):
                xa, xb = srt(TB[a](st), law), srt(TB[b](st), law)
                if not xa or not xb: continue
                for qa, qb in zip(xa, xb):
                    assert qa['rho'] == qb['rho']
                    if sel(qa['rho']):
                        for k in ('I_c', 'I_k', 'I_5'): rat.append((qb[k]/qa[k])**-0.5)
            rec[win] = [rnd(min(rat), 3), rnd(max(rat), 3)] if rat else None
        out['bounds'].append(rec)
# ---------------- 3. lattice maps (rho_F) and design table --------------------------------------------------------
M0 = ld('o2_map.json')
def mapdict(v):
    if v == 'dt': return M0
    O = {}
    for q in ld(MAPF[v])['results']: O.setdefault(str(q['law']), {}).setdefault(str(q['T']), {})[str(q['rho'])] = q['sd']
    return O
def towerdict(v):
    if v == 'dt': return ld('results_tower/tower_T.json')
    T1 = ld(TWF[v])['results']; TT = dict(rhos=RH.tolist(), T=[4.0, 8.0, 16.0, 32.0], sd={}, sdc={})
    for T in TT['T']:
        TT['sd'][str(T)] = [next(q['sd'] for q in T1 if q['T'] == T and q['rho'] == r) for r in RH]
        TT['sdc'][str(T)] = [next(q['sdc'] for q in T1 if q['T'] == T and q['rho'] == r) for r in RH]
    return TT
VM = ['dt', 'dt2_eps', 'dt2_rate']; VML = VM+['dt4_rate']
MAPS = {v: mapdict(v) for v in VML}; TOW = {v: towerdict(v) for v in VM}
out['maps'] = []
for law in (2.0, -1.0):
    for T in (1.0, 2.0, 4.0, 8.0):
        rec = dict(law=NAME[law], T=T)
        for v in VML:
            sd = np.array([MAPS[v][str(law)][str(T)][str(r)][3] for r in RH])
            rec[v] = {('nu%g' % nu): rnd(rho_at(sd*nu/0.03, 0.03), 3) for nu in (0.01, 0.03, 0.10)}
        out['maps'].append(rec)
out['tower_map_rho_F_tau0p03'] = {str(T): {v: rnd(rho_at(np.array([s[3] for s in TOW[v]['sd'][str(T)]]), 0.03), 3) for v in VM} for T in (4.0, 8.0, 16.0, 32.0)}
src = open('design_rule.py').read()
assert src.count("'o2_map.json'") == 1 and src.count("'results_tower/tower_T.json'") == 1 and src.count("'results_review/design_rule.json'") == 1
DR = {}
for v in VM:
    a, b, o = 'results_review/rate_%s_o2_map.json' % v, 'results_review/rate_%s_tower_T.json' % v, 'results_review/rate_%s_design_rule.json' % v
    json.dump(MAPS[v], open(a, 'w')); json.dump(TOW[v], open(b, 'w'))
    s = src.replace("'o2_map.json'", repr(a)).replace("'results_tower/tower_T.json'", repr(b)).replace("'results_review/design_rule.json'", repr(o))
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(s, 'design_rule.py', 'exec'), {'__name__': 'dr', '__file__': os.path.abspath('design_rule.py')})
    DR[v] = ld(o)
assert json.dumps(DR['dt']['cases']) == json.dumps(ld('results_review/design_rule.json')['cases']), 'design_rule.py on stored maps does not reproduce design_rule.json'
assert json.dumps(DR['dt2_eps']['cases']) == json.dumps(ld('results_review/dthalf_design_rule.json')['cases']), 'dt2_eps does not reproduce the round-5 half-step design table'
out['design'] = []
for cs in zip(*[DR[v]['cases'] for v in VM]):
    c0 = cs[0]; assert all((c['law'], c['T'], c['nu'], c['tau']) == (c0['law'], c0['T'], c0['nu'], c0['tau']) for c in cs)
    if c0['nu'] == 0.03: out['design'].append(dict(law=c0['law'], T=c0['T'], tau=c0['tau'], **{v: rnd(c['rho_req'], 3) for v, c in zip(VM, cs)}))
out['design_exponents'] = [dict(law=es[0]['law'], T=es[0]['T'], **{v: dict(q=rnd(e['q_rho'], 2), p=rnd(e['p_T'], 2), f=rnd(e['rho_factor_equiv_doubling_T'], 3)) for v, e in zip(VM, es)})
                           for es in zip(*[DR[v]['exponents'] for v in VM])]
# ---------------- 4. boundaries (linearity test) at dt and dt/2 fixed rate --------------------------------------------
out['boundaries'] = []
for st in ('lattice', 'tower'):
    for law in (2.0, 4.0, -1.0):
        row = dict(structure=st, law=NAME[law])
        for v in ('dt', 'dt2_eps', 'dt2_rate'):
            x = srt(TB[v](st), law); m = x[0]['m']; N = x[0]['N']; L = LIN[v](st)
            sd5 = np.array([q['I_5']**-0.5 for q in x]); sdk = np.array([q['I_k']**-0.5 for q in x])
            obs = np.array([np.median([y['cost_floor'] for y in L if y['law'] == law and y['rho'] == r]) for r in RH])
            cK = chi2.ppf(1-PFA, N-P)/N
            bk = [rho_at(sdk, 0.1), rho_at(sdk, 0.01)]
            row[v] = dict(bracket_interp=[rnd(rho_at(sd5, 0.1), 3), rnd(rho_at(sd5, 0.01), 3)], kappa_bracket=[rnd(b, 3) for b in bk],
                          rho_lin_1p5=rnd(cross(obs, 1.5), 3), rho_lin_cstar=rnd(cross(obs, cK), 3),
                          pred_cstar=rnd(rho_at(sdk, 1/(m*np.sqrt(N*(cK-1)+P))), 3), pred_1p5=rnd(rho_at(sdk, 1/(m*np.sqrt(N*(1.5-1)+P))), 3))
            r = row[v]; r['lin1p5_inside'] = bool(r['bracket_interp'][0] <= r['rho_lin_1p5'] <= r['bracket_interp'][1])
            r['cstar_inside'] = None if None in bk or r['rho_lin_cstar'] is None else bool(bk[0] <= r['rho_lin_cstar'] <= bk[1])
        out['boundaries'].append(row)
# ---------------- 5. aggregates ---------------------------------------------------------------------------------------
agg = {}
for a, b in (('dt', 'dt2_eps'), ('dt', 'dt2_rate'), ('dt2_rate', 'dt4_rate')):
    k = '%s_vs_%s' % (a, b)
    agg['maps_rhoF_max_abs_'+k] = rnd(max(abs(r[b][n]-r[a][n]) for r in out['maps'] for n in ('nu0.01', 'nu0.03', 'nu0.1') if r[a][n] and r[b][n]), 3)
    if b == 'dt4_rate': continue
    dd = [d for d in out['design'] if d[a] and d[b]]
    agg['design_'+k] = {str(t): rnd(max(abs(d[b]-d[a]) for d in dd if d['tau'] == t), 3) for t in (0.1, 0.03, 0.01)}
    agg['design_none_changed_'+k] = [(d['law'], d['T'], d['tau']) for d in out['design'] if (d[a] is None) != (d[b] is None)]
    agg['q_'+k] = [(e['law'], e['T'], e[a]['q'], e[b]['q']) for e in out['design_exponents']]
for a, b in (('dt', 'dt2_eps'), ('dt', 'dt2_rate')):
    ch = [(r['structure'], r['law'], q, r[a][q], r[b][q]) for r in out['boundaries'] for q in ('rho_lin_1p5', 'rho_lin_cstar', 'pred_cstar') if r[a][q] and r[b][q]]
    agg['boundaries_max_abs_%s_vs_%s' % (a, b)] = {q: rnd(max(abs(y-x) for s, l, qq, x, y in ch if qq == q), 3) for q in ('rho_lin_1p5', 'rho_lin_cstar', 'pred_cstar')}
for v in ('dt', 'dt2_eps', 'dt2_rate'):
    diffs = [None if (r[v][o] is None or r[v][p] is None) else round(abs(r[v][o]-r[v][p]), 3) for r in out['boundaries']
             for o, p in (('rho_lin_cstar', 'pred_cstar'), ('rho_lin_1p5', 'pred_1p5'))]
    agg['cor2_within_0p10_'+v] = sum(1 for d in diffs if d is not None and d <= 0.10); agg['cor2_absdiff_'+v] = diffs
    agg['inside_'+v] = dict(cstar=[r[v]['cstar_inside'] for r in out['boundaries']], lin1p5=[r[v]['lin1p5_inside'] for r in out['boundaries']])
agg['dahl_ratio_range'] = {r['structure']+' '+r['law']: {v: [min(r[v]), max(r[v])] for v in TB if v in r} for r in out['ratio'] if r['law'].startswith('Dahl')}
out['aggregates'] = agg
json.dump(out, open('results_review/rate_summary.json', 'w'), indent=1)
for e in out['exponents']: print(e)
for b in out['bounds']: print(b)
print(json.dumps(agg, indent=1)[:6000])
