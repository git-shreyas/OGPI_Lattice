"""Tower study T3: D-optimal sensor placement. Greedy vs exhaustive over all 40 candidate DOFs (|S| = 3, 4, 5),
and the baseline layout T5, from the per-channel Fisher matrices of run_tower_ident.py (Bouc-Wen n = 2)."""
import numpy as np, json, itertools, time
import og_exp_tower as ex
RHOS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
F = np.load('tower_F.npy')[0]                     # law BW n=2: (rho, channel, 5, 5)
F0 = 1e-2*np.eye(5); nd = F.shape[1]
def crit(Fs): return np.linalg.slogdet(F0+Fs)[1]
def sd_lnFy(Fs): return float(np.sqrt(np.linalg.inv(F0+Fs)[3, 3]))
def greedy(Fr, k):
    S = []
    for _ in range(k):
        c = [(crit(Fr[S+[j]].sum(0)), j) for j in range(nd) if j not in S]; S.append(max(c)[1])
    return S
def name(d):
    n = int(np.where(ex.M['dofmap'] == d)[0][0]); c = 'x' if ex.M['dofmap'][n, 0] == d else 'y'
    X = ex.M['X'][n]; return '%s@(%.1f,%.1f)' % (c, X[0], X[1])
t0 = time.time(); out = []
for rho in (0.5, 0.75, 1.0, 2.0, 4.0):
    Fr = F[RHOS.index(rho)]
    for k in (3, 4, 5):
        combs = np.array(list(itertools.combinations(range(nd), k)))
        vals = np.empty(len(combs))
        for a in range(0, len(combs), 200000):
            c = combs[a:a+200000]; vals[a:a+len(c)] = np.linalg.slogdet(F0[None]+Fr[c].sum(1))[1]
        best = combs[np.argmax(vals)].tolist(); g = greedy(Fr, k); vg = crit(Fr[g].sum(0)); vb = vals.max()
        rec = dict(rho=rho, k=k, ncomb=len(combs), greedy=g, best=best, gap=float(vb-vg), equal=bool(abs(vb-vg) < 1e-9),
                   pct_greedy=float((vals <= vg+1e-12).mean()*100), sd_greedy=sd_lnFy(Fr[g].sum(0)), sd_best=sd_lnFy(Fr[best].sum(0)),
                   sd_median_random=float(np.median([sd_lnFy(Fr[c].sum(0)) for c in combs[np.random.default_rng(0).choice(len(combs), 2000, replace=False)]])))
        if k == 5: rec['sd_T5'] = sd_lnFy(Fr[ex.LAY_T5].sum(0)); rec['crit_T5_pct'] = float((vals <= crit(Fr[ex.LAY_T5].sum(0))+1e-12).mean()*100)
        out.append(rec)
        print('rho=%.2f |S|=%d  %7d layouts  greedy==opt: %s (gap %.1e)  sd(lnFy): greedy %.2e  best %.2e  median random %.2e%s' % (
            rho, k, len(combs), rec['equal'], rec['gap'], rec['sd_greedy'], rec['sd_best'], rec['sd_median_random'],
            ('  T5 %.2e (percentile %.1f)' % (rec['sd_T5'], rec['crit_T5_pct'])) if k == 5 else ''))
        if k == 5: print('     greedy layout:', [name(d) for d in g])
json.dump(out, open('tower_sensors.json', 'w')); print('elapsed %.0fs' % (time.time()-t0))
