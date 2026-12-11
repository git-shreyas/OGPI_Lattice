"""Round-4 review: Fisher maps and excitation design rule for ABSOLUTE noise.
The stored maps (o2_map.json, lattice; results_tower/tower_T.json, planar tower) use relative noise: one sigma for all
channels, sigma(rho) = nu x global rms of the clean response at that activation level. For absolute noise the sigma is fixed;
here it is set to nu x the global rms of the clean response at rho = 1 (same record length T). Since sigma is common to all
channels, the Fisher matrix scales by 1/sigma^2 and
    sd_abs(rho) = sd_rel(rho) x sigma_abs/sigma_rel(rho) = sd_rel(rho) x rms(1)/rms(rho)
exactly, so only the clean rms at each grid point is needed (one simulation per point, same model, time step, amplitude
calibration and output channels as the stored maps).
Outputs: local exponents of sd(ln F_y) in rho (relative and absolute), Fisher boundaries for tau = 0.03 and nu = 1, 3, 10 %,
and rho_req of the design rule (as design_rule.py) for absolute noise.
Run from python_twin/:  python abs_noise_maps.py  -> results_review/abs_noise_maps.json"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, multiprocessing as mp

def rho_req(rhos, sd, tau):          # as in design_rule.py (copied: importing that script would rerun it)
    lr, ls = np.log(rhos), np.log(sd)
    for k in range(1, len(rhos)):
        if ls[k] <= np.log(tau) < ls[k-1]:
            f = (np.log(tau)-ls[k-1])/(ls[k]-ls[k-1]); return float(np.exp(lr[k-1]+f*(lr[k]-lr[k-1])))
    return float(rhos[0]) if ls[0] <= np.log(tau) else None
RH = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; TAUS = [0.1, 0.03, 0.01]; NUS = [0.01, 0.03, 0.10]

def rms_lattice(a):
    law, T, rho = a
    import og_exp as ex
    from og_core import THETA_NOM
    ex.CFG['T'] = T; ex._AMP_CACHE.clear(); A = ex.amplitude(rho)
    y0 = ex.model_output(THETA_NOM, A, np.arange(ex._M['ndof']), nbw=law)
    return ('lattice', law, T, rho, float(np.sqrt(np.mean(y0**2))))

def rms_tower(a):
    T, rho = a
    import og_exp_tower as ex, og_exp_nn as _b
    from og_nn import THETA_NOM
    ex.CFG['T'] = T; _b._AMP_CACHE.clear(); A = ex.amplitude(rho)
    y0 = ex.model_output(THETA_NOM, A, np.arange(ex.M['ndof']), nbw=np.array([2.0]))
    return ('tower', 2.0, T, rho, float(np.sqrt(np.mean(y0**2))))

def wrap(a): return rms_lattice(a[1:]) if a[0] == 'L' else rms_tower(a[1:])

if __name__ == '__main__':
    t0 = time.time(); L = json.load(open('o2_map.json')); TT = json.load(open('results_tower/tower_T.json'))
    jobs = [('L', law, float(T), r) for law in (2.0, -1.0) for T in L['2.0'] for r in RH]+[('T', float(T), r) for T in TT['T'] for r in TT['rhos']]
    with mp.Pool(10) as p: R = p.map(wrap, jobs)
    rms = {(s, l, T, r): v for s, l, T, r, v in R}
    series = []
    for law, name in ((2.0, 'lattice, Bouc-Wen n=2'), (-1.0, 'lattice, Dahl i=1')):
        for T, row in L[str(law)].items():
            sd = np.array([row[str(r) if str(r) in row else repr(r)][3] for r in RH])
            series.append(('lattice', law, name, float(T), np.array(RH), sd))
    for T in TT['T']:
        series.append(('tower', 2.0, 'tower, Bouc-Wen n=2', float(T), np.array(TT['rhos'], float), np.array([s[3] for s in TT['sd'][str(T)]])))
    out = dict(reference='absolute sigma = nu x global rms of the clean response at rho = 1, same T', series=[], design=[])
    for st, law, name, T, rh, sd in series:
        rr = np.array([rms[(st, law, T, r)] for r in rh]); ref = rms[(st, law, T, 1.0)]
        sda = sd*ref/rr
        slope = lambda s: (-np.diff(np.log(s))/np.diff(np.log(rh))).tolist()
        rec = dict(structure=st, law=name, T=T, rho=rh.tolist(), rms_ratio=(rr/ref).tolist(), sd_rel=sd.tolist(), sd_abs=sda.tolist(),
                   slope_rel=slope(sd), slope_abs=slope(sda), slope_rms=(np.diff(np.log(rr))/np.diff(np.log(rh))).tolist())
        rec['boundary'] = {('%g' % nu): dict(rel=rho_req(rh, sd*nu/0.03, 0.03), abs=rho_req(rh, sda*nu/0.03, 0.03)) for nu in NUS}
        out['series'].append(rec)
        for nu in NUS:
            for tau in TAUS:
                out['design'].append(dict(structure=st, law=name, T=T, nu=nu, tau=tau, rho_req_rel=rho_req(rh, sd*nu/0.03, tau),
                                          rho_req_abs=rho_req(rh, sda*nu/0.03, tau)))
        print('%-22s T=%4.0f  rms(rho)/rms(1): %s' % (name, T, ' '.join('%.3f' % v for v in rr/ref)))
        print('    local slope -dln sd/dln rho  rel: %s' % ' '.join('%5.2f' % v for v in rec['slope_rel']))
        print('                                 abs: %s' % ' '.join('%5.2f' % v for v in rec['slope_abs']))
        print('    boundary tau=0.03: ' + '  '.join('nu %g%%: rel %s abs %s' % (100*nu, *['%.3f' % v if v else 'n/a' for v in (rec['boundary']['%g' % nu]['rel'], rec['boundary']['%g' % nu]['abs'])]) for nu in NUS))
    json.dump(out, open('results_review/abs_noise_maps.json', 'w'), indent=1)
    print('elapsed %.0fs' % (time.time()-t0))
