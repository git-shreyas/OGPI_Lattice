"""LaTeX tables for the flexible parametric baselines, from results_review/closure_baseline_summary.json (sum_closure_baseline.py).
Main-text table: per truth and rho, failed fits, median |ln F_y error| and median law error for the closure, generalised Bouc-Wen
(gBW) and free-exponent Dahl (gDahl). Supplement table: adds median cost/floor, median held-out error, Laplace coverage of ln F_y
(passed fits) and the median fitted shape parameters.
usage (from python_twin/): python make_tab_baseline.py -> results_review/tab_baseline_main.tex, results_review/tab_baseline_supp.tex"""
import os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open('results_review/closure_baseline_summary.json'))['cells']
TR_ALL = [('bw2', 'Bouc--Wen $n=2$'), ('bw1', 'Bouc--Wen $n=1$'), ('bw4', 'Bouc--Wen $n=4$'), ('asym', 'Bouc--Wen $(2;0.75,0.25)$'), ('dahl2', 'Dahl $i=2$'),
      ('mix14', 'Two-stage $(1,4)$'), ('tc24', 'Tension--compression $(2,4)$')]
ME = ['closure', 'gbw', 'gdahl']
TR = [t for t in TR_ALL if '%s|0.5|closure' % t[0] in S]   # truths with results

def sci(x, signed=False):
    """Two significant figures; scientific notation below 0.01 or from 100 on; signed=True writes the sign of x."""
    if x is None or not np.isfinite(x): return '--'
    sg = ('$-$' if x < 0 else '$+$') if signed else ('$-$' if x < 0 else '')
    a = abs(x)
    if a == 0: return '0'
    if 0.01 <= a < 100:
        t = '%#.2g' % a
        return sg+(t[:-1] if t.endswith('.') else t)
    e = int(np.floor(np.log10(a))); m = round(a/10**e, 1)
    if m >= 10: m /= 10; e += 1
    return '$%s%.1f\\times10^{%d}$' % ({'$-$': '-', '$+$': '+', '': ''}[sg], m, e)

def fail(s): return '%d/%d' % (s['failed'], s['n'])

main = [r'\begin{tabular}{@{}lc ccc ccc ccc@{}}', r'\toprule',
        r' & & \multicolumn{3}{c}{Failed} & \multicolumn{3}{c}{Median $|\ln F_y$ error$|$} & \multicolumn{3}{c}{Median law error} \\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
        r'Truth & $\rho$ & Closure & gBW & gDahl & Closure & gBW & gDahl & Closure & gBW & gDahl\\', r'\midrule']
supp = [r'\begin{tabular}{@{}lcl cccccl@{}}', r'\toprule',
        r'Truth & $\rho$ & Method & Failed & Cost/floor & $\ln F_y$ error & Held-out error & Coverage & Fitted shape\\', r'\midrule']
for ti, (t, name) in enumerate(TR):
    for ri, rho in enumerate((0.5, 2.0, 5.0)):
        ss = [S['%s|%g|%s' % (t, rho, m)] for m in ME]
        main.append('%s & %g & %s & %s & %s & %s & %s & %s & %s & %s & %s\\\\' % (
            name if ri == 0 else '', rho, *[fail(s) for s in ss], *[sci(s['abserr_med']) for s in ss], *[sci(s['herr_med']) for s in ss]))
        for mi, (m, s) in enumerate(zip(ME, ss)):
            sh = ''
            if m != 'closure':
                ks = list(s['shapes'][0].keys())
                sh = ', '.join('$%s=%.2f$' % ({'n': 'n', 'beta': '\\beta', 'i': 'i'}[k], np.median([x[k] for x in s['shapes']])) for k in ks)
            supp.append('%s & %s & %s & %s & %.2f & %s & %s & %s & %s\\\\' % (
                name if (ri == 0 and mi == 0) else '', ('%g' % rho) if mi == 0 else '', {'closure': 'Closure', 'gbw': 'gBW', 'gdahl': 'gDahl'}[m],
                fail(s), s['cost_med'], sci(s['err_med'], signed=True),
                sci(s['heldout_med']), s['cover'] if s['cover'] else '--', sh))
        if ri < 2: supp.append(r'\addlinespace[2pt]')
    if ti < len(TR)-1: main.append(r'\midrule'); supp.append(r'\midrule')
main += [r'\bottomrule', r'\end{tabular}']; supp += [r'\bottomrule', r'\end{tabular}']
open('results_review/tab_baseline_main.tex', 'w').write('\n'.join(main)+'\n')
open('results_review/tab_baseline_supp.tex', 'w').write('\n'.join(supp)+'\n')
print('\n'.join(main))
