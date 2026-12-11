import sys, json, time, multiprocessing as mp
import lintest_robust_lib as L
done = json.load(open('results_regime/lintest_robust_part1.json'))
key = lambda c, l, r, s, k: (c, l, r, s, k)
have = {key(d['case'], d['law'], d['rho'], d['seed'], d['kbd']) for d in done}
RH = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
jobs = [('C', l, r, s, 0.0) for l in (2.0, -1.0) for r in RH for s in (0, 1)]
jobs += [(c, 2.0, r, 0, k) for c in ('A', 'B') for k in (1e6, 3e6) for r in (0.1, 0.35, 0.5, 0.75, 1.0, 1.5)]
jobs = [j for j in jobs if key(*j) not in have]
if __name__ == '__main__':
    out = list(done); t0 = time.time(); print(len(jobs), 'jobs', flush=True)
    with mp.Pool(int(sys.argv[1])) as p:
        for res in p.imap_unordered(L.job, jobs):
            out.append(res); json.dump(out, open('results_regime/lintest_robust.json', 'w'))
            print(len(out), res['case'], res['law'], res['rho'], res['seed'], '%.0e' % res['kbd'], '%.3f' % res['cost_floor'], '%.2f' % res['sig_ratio'], '%.2f' % res['band_ratio'], '%.0fs' % (time.time()-t0), flush=True)
