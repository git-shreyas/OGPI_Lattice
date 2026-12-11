"""A3: excitation design rule ("how hard to shake").
From the stored Fisher maps (marginal sd(ln F_y), all five parameters unknown, 3% noise) over activation ratio rho and record
length T, and the exact noise scaling sd proportional to the noise level nu, compute the activation ratio rho_req needed to reach a
target uncertainty tau, and the corresponding peak ground acceleration PGA_req = rho_req x PGA(rho=1) (the amplitude is
proportional to rho because rho is calibrated on the elastic model).
Interpolation: log sd piecewise linear in log rho on the computed grid; tau is reached at the first crossing.
Inputs: o2_map.json (lattice, layout S5), results_tower/tower_T.json (planar tower, layout T5).
Run from python_twin/:  python design_rule.py  -> results_review/design_rule.json"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
G = 9.81
TAUS = [0.1, 0.03, 0.01]; NUS = [0.01, 0.03, 0.10]

def rho_req(rhos, sd, tau):
    lr, ls = np.log(rhos), np.log(sd)
    for k in range(1, len(rhos)):
        if ls[k] <= np.log(tau) < ls[k-1]:
            f = (np.log(tau)-ls[k-1])/(ls[k]-ls[k-1]); return float(np.exp(lr[k-1]+f*(lr[k]-lr[k-1])))
    return float(rhos[0]) if ls[0] <= np.log(tau) else None

def pga_per_rho(mod, cache, excitation, T):
    """PGA [g] at rho = 1 for record length T (the amplitude is calibrated for each T, as in the Fisher maps), and A(2)/A(1)."""
    mod.CFG['T'] = T; cache._AMP_CACHE.clear()
    A1 = mod.amplitude(1.0); A2 = mod.amplitude(2.0)
    t = np.arange(int(round(T/0.0005))+1)*0.0005
    return float(np.abs(excitation(t, A1)).max()/G), float(A2/A1)

out = dict(cases=[])
# lattice
L = json.load(open('o2_map.json'))
import og_exp as exl                       # the module used for o2_map.json (run_o2_map.py)
PGL = {T: pga_per_rho(exl, exl, exl.excitation, float(T)) for T in L['2.0']}
for law, name, m in (('2.0', 'lattice, Bouc-Wen n=2', 2), ('-1.0', 'lattice, Dahl i=1', 1)):
    for T, row in L[law].items():
        rh = sorted(float(r) for r in row); sd = [row[str(r) if str(r) in row else repr(r)][3] for r in rh]
        for nu in NUS:
            for tau in TAUS:
                r = rho_req(rh, np.array(sd)*nu/0.03, tau)
                out['cases'].append(dict(structure='lattice', law=name, m=m, T=float(T), nu=nu, tau=tau, rho_req=r,
                                         pga_req_g=None if r is None else r*PGL[T][0]))
# tower
TT = json.load(open('results_tower/tower_T.json'))
import og_exp_tower as ext                 # as in run_tower_T.py: amplitude cache lives in og_exp_nn
import og_exp_nn as _b
from og_nn import excitation as exc_nn
PGT = {T: pga_per_rho(ext, _b, exc_nn, float(T)) for T in TT['T']}
for T in TT['T']:
    sd = [s[3] for s in TT['sd'][str(T)]]
    for nu in NUS:
        for tau in TAUS:
            r = rho_req(TT['rhos'], np.array(sd)*nu/0.03, tau)
            out['cases'].append(dict(structure='tower', law='tower, Bouc-Wen n=2', m=2, T=float(T), nu=nu, tau=tau, rho_req=r,
                                     pga_req_g=None if r is None else r*PGT[T][0]))
# local exponents at the design point (nu = 3%, tau = 0.03): sd ~ rho^-q (slope of the bracketing grid segment) and
# sd ~ T^-p at fixed rho = rho_req (log-log interpolation between neighbouring record lengths); doubling T is then worth
# the same as multiplying the activation ratio by 2^(p/q)
def sd_at(rhos, sd, r):
    return float(np.exp(np.interp(np.log(r), np.log(rhos), np.log(sd))))
def slope_rho(rhos, sd, r):
    lr, ls = np.log(rhos), np.log(sd); k = int(np.searchsorted(lr, np.log(r)))
    k = min(max(k, 1), len(lr)-1); return float(-(ls[k]-ls[k-1])/(lr[k]-lr[k-1]))
series = []
for law, name in (('2.0', 'lattice, Bouc-Wen n=2'), ('-1.0', 'lattice, Dahl i=1')):
    for T, row in L[law].items():
        rh = sorted(float(r) for r in row); series.append((name, float(T), np.array(rh), np.array([row[str(r) if str(r) in row else repr(r)][3] for r in rh])))
for T in TT['T']:
    series.append(('tower, Bouc-Wen n=2', float(T), np.array(TT['rhos'], float), np.array([s[3] for s in TT['sd'][str(T)]])))
out['exponents'] = []
for name, T, rh, sd in series:
    r = rho_req(rh, sd, 0.03)
    if r is None: continue
    q = slope_rho(rh, sd, r)
    Ts = sorted(t for n2, t, _, _ in series if n2 == name)
    i = Ts.index(T); j = i+1 if i+1 < len(Ts) else i-1
    sdj = [x for x in series if x[0] == name and x[1] == Ts[j]][0]
    p = float(-(np.log(sd_at(sdj[2], sdj[3], r))-np.log(sd_at(rh, sd, r)))/(np.log(Ts[j])-np.log(T)))
    out['exponents'].append(dict(law=name, T=T, rho_req=r, q_rho=q, p_T=p, rho_factor_equiv_doubling_T=float(2**(p/q))))
    print('%-22s T=%4.0f rho_req=%.3f  q(rho)=%.2f  p(T)=%.2f  doubling T ~ rho x %.3f' % (name, T, r, q, p, 2**(p/q)))
out['pga_rho1_g'] = dict(lattice={str(k): v[0] for k, v in PGL.items()}, tower={str(k): v[0] for k, v in PGT.items()})
out['amp_ratio_rho2_rho1'] = dict(lattice={str(k): v[1] for k, v in PGL.items()}, tower={str(k): v[1] for k, v in PGT.items()})
json.dump(out, open('results_review/design_rule.json', 'w'), indent=1)
print('PGA at rho=1 [g] by T: lattice', {k: round(v[0], 4) for k, v in PGL.items()}, ' tower', {k: round(v[0], 4) for k, v in PGT.items()})
print('A(2)/A(1):', [round(v[1], 4) for v in PGL.values()], [round(v[1], 4) for v in PGT.values()])
for c in out['cases']:
    if c['nu'] == 0.03 or c['tau'] == 0.03:
        print('%-24s T=%5.1f nu=%4.0f%% tau=%.2f  rho_req=%s  PGA=%s' % (c['law'], c['T'], 100*c['nu'], c['tau'],
              'n/a' if c['rho_req'] is None else '%.3f' % c['rho_req'], 'n/a' if c['pga_req_g'] is None else '%.3f g' % c['pga_req_g']))
