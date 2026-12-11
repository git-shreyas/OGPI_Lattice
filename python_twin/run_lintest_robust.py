import sys, json, time, multiprocessing as mp, numpy as np
import lintest_robust_lib as L
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]; LAWS = [2.0, -1.0]; SEEDS = [0, 1]; KBD = [1e6, 3e6]
if __name__ == '__main__':
    jobs = [('C', l, r, s, 0.0) for l in LAWS for r in RHOS for s in SEEDS]
    jobs += [(c, l, r, s, k) for c in ('A', 'B') for k in KBD for l in LAWS for r in RHOS for s in SEEDS]
    t0 = time.time(); out = []
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for res in p.imap_unordered(L.job, jobs):
            out.append(res); json.dump(out, open('results_regime/lintest_robust.json', 'w'))
            print(len(out), res['case'], res['law'], res['rho'], res['seed'], '%.0e' % res['kbd'], '%.3f' % res['cost_floor'], '%.2f' % res['sig_ratio'], '%.2f' % res['band_ratio'], '%.0fs' % (time.time()-t0), flush=True)
