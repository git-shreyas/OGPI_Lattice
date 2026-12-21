"""Apply the closure's restart rule to the matched PINN runs of run_pinn7.py and print one line per (residual unit, seed).
Rule: the first fit is kept if its simulated cost is below 1.5x the noise floor; otherwise up to two restarts, lowest cost kept."""
import json, glob, re
out = []
for conf in ('causal100', 'causal100_fyscaled'):
    for seed in (0, 1, 2):
        T = {}
        for f in glob.glob('results_softpinn/pinn7_%s_s%d_try?.json' % (conf, seed)):
            r = json.load(open(f)); T[r['restart']] = r
        if 0 not in T: print(conf, seed, 'missing'); continue
        best = T[0]; used = [0]
        for k in (1, 2):
            if best['cost']/best['cost_floor'] < 1.5 or k not in T: break
            used.append(k)
            if T[k]['cost'] < best['cost']: best = T[k]
        rec = dict(conf=conf, seed=seed, kept_try=best['restart'], tries=[dict(k=k, cost_floor=T[k]['cost']/T[k]['cost_floor'], lnFy_err=T[k]['lnFy_err'],
                   heldout=T[k]['heldout']) for k in used], lnFy_err=best['lnFy_err'], cost_floor=best['cost']/best['cost_floor'], heldout=best['heldout'], x2amp=best['x2amp'])
        out.append(rec)
        print('%-20s seed %d kept try %d: lnFy err %+.3f  cost/floor %.1f  heldout %.3f  x2amp %.3f | tries ' % (conf, seed, rec['kept_try'], rec['lnFy_err'], rec['cost_floor'], rec['heldout'], rec['x2amp'])
              + '; '.join('k%d %.1f %+.2f %.2f' % (t['k'], t['cost_floor'], t['lnFy_err'], t['heldout']) for t in rec['tries']))
json.dump(out, open('results_softpinn/pinn7_summary.json', 'w'), indent=1)
