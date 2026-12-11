"""Round-5 review, item 7: compare every Fisher-based deliverable and the linearity-test boundaries at the identification
step (stored results) and at half of it (run_dt_half.py). The same interpolation code as the paper's scripts is used
(est_sigma_thresholds.py for brackets and boundaries, design_rule.py for the design table, run_o2_map.py for the maps).
Run from python_twin/:  python sum_dt_half.py  -> results_review/dthalf_summary.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); P = 3; PFA = 1e-3
NAME = {2.0: 'BW m=2', 4.0: 'BW m=4', -1.0: 'Dahl m=1', -2.0: 'Dahl i=2'}
ld = lambda f: json.load(open(f))
H = lambda part, st=None: ld('results_review/dthalf_%s%s.json' % (part, '' if st is None else '_'+st))['results']

def cross(c, thr):                                   # est_sigma_thresholds.cross
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]:
            return float(np.exp(np.log(RH[i])+(np.log(thr)-np.log(c[i]))*(np.log(RH[i+1])-np.log(RH[i]))/(np.log(c[i+1])-np.log(c[i]))))
def rho_at(sd, tau, rh=RH):                           # est_sigma_thresholds.rho_at
    ls = np.log(sd)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]:
            return float(np.exp(np.log(rh[i])+(np.log(tau)-ls[i])*(np.log(rh[i+1])-np.log(rh[i]))/(ls[i+1]-ls[i])))
def rho_grid(sd, tau, rh=RH):                         # run_o2_map.py: geometric mid-point of the first grid crossing
    i = next((k for k, v in enumerate(sd) if v < tau), None)
    return None if i is None else (float(rh[0]) if i == 0 else float(np.sqrt(rh[i-1]*rh[i])))
def slope(rh, sd):
    x, y = np.log(rh), np.log(sd); p, C = np.polyfit(x, y, 1, cov=True); return float(p[0]), float(np.sqrt(C[0, 0]))
def rnd(x, k=4): return None if x is None else round(float(x), k)

out = dict(dt=dict(lattice=[0.000625, 0.0003125], tower=[0.001, 0.0005]))
# ---------------- 1. stick-window exponents, m^2 lambda / I_kappa, condition numbers (theory_B quantities) ----------
out['exponents'] = []; out['ratio'] = []
for st in ('lattice', 'tower'):
    B0 = ld('results_theory/theoryB_%s.json' % st); B1 = H('theoryB', st)
    for law in (2.0, 4.0, -1.0, -2.0):
        x1 = sorted([q for q in B1 if q['law'] == law], key=lambda q: q['rho'])
        if not x1: continue
        x0 = sorted([q for q in B0 if q['law'] == law], key=lambda q: q['rho'])
        w = [q['rho'] <= 0.75 for q in x1]
        s1 = slope(RH[w], np.array([q['I_c']**-0.5 for q in x1])[w])
        s0 = slope(RH[w], np.array([q['I_c']**-0.5 for q in x0])[w]) if x0 else (None, None)
        out['exponents'].append(dict(structure=st, law=NAME[law], slope_dt=s0[0], se2_dt=None if s0[1] is None else 2*s0[1],
                                     slope_dthalf=s1[0], se2_dthalf=2*s1[1]))
        if x0:
            out['ratio'].append(dict(structure=st, law=NAME[law], rho=[q['rho'] for q in x1 if q['rho'] <= 0.75],
                                     ratio_dt=[rnd(q['ratio'], 3) for q in x0 if q['rho'] <= 0.75],
                                     ratio_dthalf=[rnd(q['ratio'], 3) for q in x1 if q['rho'] <= 0.75]))
# ---------------- 2. Table 5: Fisher brackets, detector boundaries and Corollary-2 predictions ----------------------
out['boundaries'] = []
for st in ('lattice', 'tower'):
    B = dict(dt=ld('results_theory/theoryB_%s.json' % st), dthalf=H('theoryB', st))
    L = dict(dt=ld('results_regime/lintest_%s.json' % st), dthalf=H('lintest', st))
    for law in (2.0, 4.0, -1.0):
        row = dict(structure=st, law=NAME[law])
        for k in ('dt', 'dthalf'):
            x = sorted([q for q in B[k] if q['law'] == law], key=lambda q: q['rho']); m = x[0]['m']; N = x[0]['N']
            sd5 = np.array([q['I_5']**-0.5 for q in x]); sdk = np.array([q['I_k']**-0.5 for q in x])
            obs = np.array([np.median([y['cost_floor'] for y in L[k] if y['law'] == law and y['rho'] == r]) for r in RH])
            cK = chi2.ppf(1-PFA, N-P)/N
            row[k] = dict(bracket_grid=[rho_grid(sd5, 0.1), rho_grid(sd5, 0.01)], bracket_interp=[rnd(rho_at(sd5, 0.1), 3), rnd(rho_at(sd5, 0.01), 3)],
                          rho_lin_1p5=rnd(cross(obs, 1.5), 3), rho_lin_cstar=rnd(cross(obs, cK), 3),
                          pred_cstar=rnd(rho_at(sdk, 1/(m*np.sqrt(N*(cK-1)+P))), 3), pred_1p5=rnd(rho_at(sdk, 1/(m*np.sqrt(N*(1.5-1)+P))), 3),
                          median_cost=[rnd(c, 3) for c in obs])
        out['boundaries'].append(row)
# ---------------- 3. lattice Fisher maps: boundary rho_F (sd(ln F_y) = 0.03) and condition numbers -------------------
M0 = ld('o2_map.json'); M1 = H('map')
def map_sd(k, law, T):
    if k == 'dt': return np.array([M0[str(law)][str(T)][str(r)][3] for r in RH])
    return np.array([next(q['sd'][3] for q in M1 if q['law'] == law and q['T'] == T and q['rho'] == r) for r in RH])
out['maps'] = []
for law in (2.0, -1.0):
    for T in (1.0, 2.0, 4.0, 8.0):
        rec = dict(law=NAME[law], T=T)
        for k in ('dt', 'dthalf'):
            sd = map_sd(k, law, T); rec[k] = {('nu%g' % nu): rnd(rho_at(sd*nu/0.03, 0.03), 3) for nu in (0.01, 0.03, 0.10)}
            rec['sd_ratio_max_'+k] = None
        sd0, sd1 = map_sd('dt', law, T), map_sd('dthalf', law, T)
        rec['sd_lnFy_ratio_dthalf_over_dt'] = [rnd(a/b, 3) for a, b in zip(sd1, sd0)]
        out['maps'].append(rec)
    for k in ('sd_ratio_max_dt', 'sd_ratio_max_dthalf'):
        for r in out['maps']: r.pop(k, None)
C0 = ld('cond_results.json'); out['cond'] = []
for law, nm in ((2.0, 'BW n=2'), (-1.0, 'Dahl i=1')):
    c1 = [next(q['cond'] for q in M1 if q['law'] == law and q['T'] == 4.0 and q['rho'] == r) for r in RH]
    out['cond'].append(dict(law=nm, rho=RH.tolist(), cond_dt=[float('%.3g' % c) for c in C0[nm]['kappa']], cond_dthalf=[float('%.3g' % c) for c in c1]))
# ---------------- 4. planar-tower map and the design table (design_rule.py on the half-step maps) --------------------
TT0 = ld('results_tower/tower_T.json'); T1 = H('towermap')
TT1 = dict(rhos=RH.tolist(), T=[4.0, 8.0, 16.0, 32.0], sd={}, sdc={})
for T in TT1['T']:
    TT1['sd'][str(T)] = [next(q['sd'] for q in T1 if q['T'] == T and q['rho'] == r) for r in RH]
    TT1['sdc'][str(T)] = [next(q['sdc'] for q in T1 if q['T'] == T and q['rho'] == r) for r in RH]
json.dump(TT1, open('results_review/dthalf_tower_T.json', 'w'))
O1 = {}
for q in M1: O1.setdefault(str(q['law']), {}).setdefault(str(q['T']), {})[str(q['rho'])] = q['sd']
json.dump(O1, open('results_review/dthalf_o2_map.json', 'w'))
src = open('design_rule.py').read()
assert src.count("'o2_map.json'") == 1 and src.count("'results_tower/tower_T.json'") == 1 and src.count("'results_review/design_rule.json'") == 1
for tag, a, b, o in (('dt', 'o2_map.json', 'results_tower/tower_T.json', 'results_review/dthalf_design_rule_check_dt.json'),
                     ('dthalf', 'results_review/dthalf_o2_map.json', 'results_review/dthalf_tower_T.json', 'results_review/dthalf_design_rule.json')):
    s = src.replace("'o2_map.json'", repr(a)).replace("'results_tower/tower_T.json'", repr(b)).replace("'results_review/design_rule.json'", repr(o))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(s, 'design_rule.py', 'exec'), {'__name__': 'dr', '__file__': os.path.abspath('design_rule.py')})
D0, D1, Dref = ld('results_review/dthalf_design_rule_check_dt.json'), ld('results_review/dthalf_design_rule.json'), ld('results_review/design_rule.json')
assert json.dumps(D0['cases']) == json.dumps(Dref['cases']), 'design_rule.py on stored maps does not reproduce design_rule.json'
out['design'] = []
for c0, c1 in zip(D0['cases'], D1['cases']):
    assert (c0['law'], c0['T'], c0['nu'], c0['tau']) == (c1['law'], c1['T'], c1['nu'], c1['tau'])
    if c0['nu'] == 0.03:
        out['design'].append(dict(law=c0['law'], T=c0['T'], tau=c0['tau'], rho_req_dt=rnd(c0['rho_req'], 3), rho_req_dthalf=rnd(c1['rho_req'], 3),
                                  pga_dt=rnd(c0['pga_req_g'], 3), pga_dthalf=rnd(c1['pga_req_g'], 3)))
out['design_exponents'] = [dict(law=a['law'], T=a['T'], q_dt=rnd(a['q_rho'], 2), q_dthalf=rnd(b['q_rho'], 2), p_dt=rnd(a['p_T'], 2), p_dthalf=rnd(b['p_T'], 2),
                                f_dt=rnd(a['rho_factor_equiv_doubling_T'], 3), f_dthalf=rnd(b['rho_factor_equiv_doubling_T'], 3))
                           for a, b in zip(D0['exponents'], D1['exponents'])]
# ---------------- 5. aggregates --------------------------------------------------------------------------------------
def rel(a, b): return abs(np.log(b/a))
dd = [d for d in out['design'] if d['rho_req_dt'] and d['rho_req_dthalf']]
agg = dict(design_n=len(dd), design_max_abs_change=rnd(max(abs(d['rho_req_dthalf']-d['rho_req_dt']) for d in dd), 3),
           design_max_rel_change=rnd(max(abs(d['rho_req_dthalf']/d['rho_req_dt']-1) for d in dd), 3),
           design_by_law={lw: dict(max_abs=rnd(max(abs(d['rho_req_dthalf']-d['rho_req_dt']) for d in dd if d['law'] == lw), 3),
                                   max_rel=rnd(max(abs(d['rho_req_dthalf']/d['rho_req_dt']-1) for d in dd if d['law'] == lw), 3)) for lw in sorted({d['law'] for d in dd})},
           design_none_changed=[(d['law'], d['T'], d['tau']) for d in out['design'] if (d['rho_req_dt'] is None) != (d['rho_req_dthalf'] is None)])
mp_ = [(r['law'], r['T'], nu, r['dt'][nu], r['dthalf'][nu]) for r in out['maps'] for nu in ('nu0.01', 'nu0.03', 'nu0.1') if r['dt'][nu] and r['dthalf'][nu]]
agg['maps_rhoF_max_abs_change'] = rnd(max(abs(b-a) for *_, a, b in mp_), 3)
agg['maps_rhoF_range'] = {lw: dict(dt=[min(a for l, T, n, a, b in mp_ if l == lw), max(a for l, T, n, a, b in mp_ if l == lw)],
                                   dthalf=[min(b for l, T, n, a, b in mp_ if l == lw), max(b for l, T, n, a, b in mp_ if l == lw)]) for lw in ('BW m=2', 'Dahl m=1')}
agg['maps_sd_lnFy_ratio_range'] = {lw: dict(rho_le_0p75=[min(x for r in out['maps'] if r['law'] == lw for x, rr in zip(r['sd_lnFy_ratio_dthalf_over_dt'], RH) if rr <= 0.75),
                                                         max(x for r in out['maps'] if r['law'] == lw for x, rr in zip(r['sd_lnFy_ratio_dthalf_over_dt'], RH) if rr <= 0.75)],
                                            rho_ge_1=[min(x for r in out['maps'] if r['law'] == lw for x, rr in zip(r['sd_lnFy_ratio_dthalf_over_dt'], RH) if rr >= 1),
                                                      max(x for r in out['maps'] if r['law'] == lw for x, rr in zip(r['sd_lnFy_ratio_dthalf_over_dt'], RH) if rr >= 1)])
                                     for lw in ('BW m=2', 'Dahl m=1')}
bd = []
for r in out['boundaries']:
    for key in ('rho_lin_1p5', 'rho_lin_cstar', 'pred_cstar'):
        if r['dt'][key] and r['dthalf'][key]: bd.append((r['structure'], r['law'], key, r['dt'][key], r['dthalf'][key]))
agg['boundaries_max_abs_change'] = {key: rnd(max(abs(b-a) for s, l, k, a, b in bd if k == key), 3) for key in ('rho_lin_1p5', 'rho_lin_cstar', 'pred_cstar')}
agg['boundaries_changes'] = [dict(structure=s, law=l, quantity=k, dt=a, dthalf=b) for s, l, k, a, b in bd]
agg['brackets_interp_max_abs_change'] = rnd(max(abs(r['dthalf']['bracket_interp'][i]-r['dt']['bracket_interp'][i]) for r in out['boundaries'] for i in (0, 1)
                                              if r['dt']['bracket_interp'][i] and r['dthalf']['bracket_interp'][i]), 3)
agg['brackets_grid_changed'] = [(r['structure'], r['law'], r['dt']['bracket_grid'], r['dthalf']['bracket_grid']) for r in out['boundaries'] if r['dt']['bracket_grid'] != r['dthalf']['bracket_grid']]
# Corollary 2 agreement (|pred - obs| at c*), twelve cases: two structures x three laws x {c*, 1.5}
for k in ('dt', 'dthalf'):
    diffs = []
    for r in out['boundaries']:
        for o, p in (('rho_lin_cstar', 'pred_cstar'), ('rho_lin_1p5', 'pred_1p5')):
            diffs.append(None if (r[k][o] is None or r[k][p] is None) else round(abs(r[k][o]-r[k][p]), 3))
    agg['cor2_absdiff_'+k] = diffs; agg['cor2_within_0p10_'+k] = sum(1 for d in diffs if d is not None and d <= 0.10)
dm = [r for r in out['ratio'] if r['law'] == 'Dahl m=1']
agg['dahl_ratio_range'] = {r['structure']: dict(dt=[min(r['ratio_dt']), max(r['ratio_dt'])], dthalf=[min(r['ratio_dthalf']), max(r['ratio_dthalf'])]) for r in dm}
agg['tower_map_rho_F_tau0p03'] = {str(T): dict(dt=rnd(rho_at(np.array([s[3] for s in TT0['sd'][str(T)]]), 0.03), 3),
                                               dthalf=rnd(rho_at(np.array([s[3] for s in TT1['sd'][str(T)]]), 0.03), 3)) for T in TT1['T']}
# kappa-known brackets [rho_F^kappa(0.1), rho_F^kappa(0.01)] and whether the c* detections lie inside them; 1.5 detections vs five-parameter brackets
agg['inside'] = []
for st in ('lattice', 'tower'):
    for k, B in (('dt', ld('results_theory/theoryB_%s.json' % st)), ('dthalf', H('theoryB', st))):
        for law in (2.0, 4.0, -1.0):
            x = sorted([q for q in B if q['law'] == law], key=lambda q: q['rho']); sdk = np.array([q['I_k']**-0.5 for q in x])
            r = next(r for r in out['boundaries'] if r['structure'] == st and r['law'] == NAME[law])[k]
            bk = [rho_at(sdk, 0.1), rho_at(sdk, 0.01)]; b5 = r['bracket_interp']
            agg['inside'].append(dict(structure=st, law=NAME[law], step=k, kappa_bracket=[rnd(v, 3) for v in bk],
                                      cstar_inside=None if None in bk or r['rho_lin_cstar'] is None else bool(bk[0] <= r['rho_lin_cstar'] <= bk[1]),
                                      lin1p5_inside=bool(b5[0] <= r['rho_lin_1p5'] <= b5[1])))
agg['all_inside'] = {k: dict(cstar=[e['cstar_inside'] for e in agg['inside'] if e['step'] == k], lin1p5=[e['lin1p5_inside'] for e in agg['inside'] if e['step'] == k]) for k in ('dt', 'dthalf')}
agg['design_by_tau'] = {str(t): dict(max_abs=rnd(max(abs(d['rho_req_dthalf']-d['rho_req_dt']) for d in out['design'] if d['tau'] == t), 3),
                                    max_rel=rnd(max(abs(d['rho_req_dthalf']/d['rho_req_dt']-1) for d in out['design'] if d['tau'] == t), 3)) for t in (0.1, 0.03, 0.01)}
agg['design_pga_max_abs_change'] = rnd(max(abs(d['pga_dthalf']-d['pga_dt']) for d in out['design']), 3)
agg['lin_changes_all_upward'] = all(b >= a for s, l, k, a, b in bd if k != 'pred_cstar')
out['aggregates'] = agg
json.dump(out, open('results_review/dthalf_summary.json', 'w'), indent=1)
print(json.dumps(out['exponents'], indent=0)); print(json.dumps(agg, indent=1))
