"""Mock-review analyses 1-2: supplementary tables for the rate-scale refinement of the time step (sup:tab-rate) and the
marginal slip-load bound in the stick window (sup:tab-marginal).
Inputs: results_review/rate_summary.json (sum_rate.py), marginal_summary.json (sum_marginal.py), rate_facts.json
(make_facts_rate.py).  No new computation beyond formatting, min/max and counts.
Run from python_twin/:  python make_tab_rate.py  -> results_review/tab_rate_supp.tex, results_review/tab_marginal_supp.tex"""
import os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open('results_review/rate_summary.json'))
M = json.load(open('results_review/marginal_summary.json'))
F = json.load(open('results_review/rate_facts.json'))
LAW = {'BW m=2': 'Bouc--Wen $m=2$', 'BW m=4': 'Bouc--Wen $m=4$', 'Dahl m=1': 'Dahl $m=1$', 'Dahl i=2': 'Dahl $i=2$'}
f2 = lambda x: '--' if x is None else '%.2f' % x
f3 = lambda x: '--' if x is None else '%.3f' % x
def ex(v):
    return '--' if v is None else r'$%.3f\pm%.3f$' % (v[0], v[1])   # stored to 3 decimals: shown as stored, no re-rounding

# ------------------------------------------------------------------ sup:tab-rate
V = ['dt', 'dt2_eps', 'dt2_rate', 'dt4_rate', 'exact_dt', 'exact_dt2']
L = [r'\begin{table}[p]', r'\centering\tabfont',
     r'\caption{Time-step refinement at fixed smoothing width $\varepsilon$ and at fixed rate scale $v_0=\varepsilon\delta_y/\Delta t$. '
     r'Data step halved or quartered with the identification step; amplitudes, layouts and noise as in the paper. '
     r'Columns of (a) and (b): $\Delta t$ ($\varepsilon=10^{-3}$, as in the paper); $\Delta t/2$ with $\varepsilon=10^{-3}$ (fixed $\varepsilon$, $v_0$ doubled; Table~\ref{sup:tab-dthalf}); '
     r'$\Delta t/2$ with $\varepsilon=5\times10^{-4}$ and $\Delta t/4$ with $\varepsilon=2.5\times10^{-4}$ (fixed $v_0$); exact sign ($\varepsilon=10^{-6}$) at $\Delta t$ and $\Delta t/2$. '
     r'(a) Exponent of $\mathrm{sd}(\ln F_y\,|\,\text{others})$ on $\rho\in[0.1,0.75]$ ($\pm2$ regression standard errors). (b) $m^2\lambda/I_\kappa$ at $\rho=0.1$. '
     r'(c) Range of the factor by which the refinement changes the conditional, $\kappa$-known and five-parameter bounds on $\ln F_y$, over all laws. '
     r'(d) Interpolated Fisher bracket, detectability boundaries and prediction of Corollary~\ref{cor:thr} at $c^\ast$ (as in Table~\ref{sup:tab-dthalf}b); each cell: $\Delta t$ / $\Delta t/2$ at fixed $v_0$. '
     r'(e) Noise-free data--model difference of the learning studies (lattice, rms over the layout channels relative to the model response): data at $\Delta t/2$ with $\varepsilon=10^{-3}$ as in the paper; '
     r'data at $\Delta t/2$ with $v_0$ matched (step only); and the difference between the two data sets (rate scale only).}',
     r'\label{sup:tab-rate}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
     r'\multicolumn{8}{@{}l}{\emph{(a) Stick-window exponent}}\\',
     r'Structure & Joint law & $\Delta t$ & $\Delta t/2$, fixed $\varepsilon$ & $\Delta t/2$, fixed $v_0$ & $\Delta t/4$, fixed $v_0$ & Exact, $\Delta t$ & Exact, $\Delta t/2$\\',
     r'\midrule']
for e in R['exponents']:
    L.append(r'%s & %s & %s\\' % (e['structure'].capitalize(), LAW[e['law']], ' & '.join(ex(e.get(v)) for v in V)))
L += [r'\midrule', r'\multicolumn{8}{@{}l}{\emph{(b) $m^2\lambda/I_\kappa$ at $\rho=0.1$}}\\', r'\midrule']
for r in R['ratio']:
    L.append(r'%s & %s & %s\\' % (r['structure'].capitalize(), LAW[r['law']], ' & '.join(f3(r[v][0]) if v in r else '--' for v in V)))
L += [r'\midrule', r'\multicolumn{8}{@{}l}{\emph{(c) Factor change of the bounds on $\ln F_y$}}\\',
      r'Structure & Refinement & $\rho\le0.75$ & $\rho\ge1$ & & & & \\', r'\midrule']
PN = {('dt', 'dt2_eps'): r'$\Delta t\to\Delta t/2$, fixed $\varepsilon$', ('dt', 'dt2_rate'): r'$\Delta t\to\Delta t/2$, fixed $v_0$',
      ('dt2_rate', 'dt4_rate'): r'$\Delta t/2\to\Delta t/4$, fixed $v_0$', ('exact_dt', 'exact_dt2'): r'$\Delta t\to\Delta t/2$, exact sign'}
for b in R['bounds']:
    L.append(r'%s & %s & %s--%s & %s--%s & & & & \\' % (b['structure'].capitalize(), PN[tuple(b['pair'])], f3(b['stick'][0]), f3(b['stick'][1]), f3(b['slip'][0]), f3(b['slip'][1])))
L += [r'\midrule', r'\multicolumn{8}{@{}l}{\emph{(d) Brackets and detectability boundaries at 3\% noise}}\\',
      r'Structure & Joint law & Bracket, interp. & $\rho_{\mathrm{lin}}$ at 1.5 & $\rho_{\mathrm{lin}}$ at $c^\ast$ & Prediction at $c^\ast$ & & \\', r'\midrule']
for b in R['boundaries']:
    d, h = b['dt'], b['dt2_rate']
    pc = lambda x: r'$<0.1$' if x is None else f3(x)
    L.append(r'%s & %s & $[%s,%s]$ / $[%s,%s]$ & %s / %s & %s / %s & %s / %s & & \\' % (
        b['structure'].capitalize(), LAW[b['law']], f3(d['bracket_interp'][0]), f3(d['bracket_interp'][1]), f3(h['bracket_interp'][0]), f3(h['bracket_interp'][1]),
        f3(d['rho_lin_1p5']), f3(h['rho_lin_1p5']), f3(d['rho_lin_cstar']), f3(h['rho_lin_cstar']), pc(d['pred_cstar']), pc(h['pred_cstar'])))
L += [r'\midrule', r'\multicolumn{8}{@{}l}{\emph{(e) Data--model difference (\%), lattice}}\\',
      r'Joint law & $\rho$ & As in the paper & Step only ($v_0$ matched) & Rate scale only & & & \\', r'\midrule']
pct = lambda x: '%.3f' % (100*x)
for x in F['mismatch']:
    L.append(r'%s & %g & %s & %s & %s & & & \\' % (LAW[x['law']], x['rho'], pct(x['paper_data']), pct(x['step_only_same_v0']), pct(x['rate_scale_only'])))
L += [r'\bottomrule', r'\multicolumn{8}{@{}l}{\footnotesize Dahl $i=2$ was not rerun at $\Delta t$; Table~\ref{tab:stick} gives its $\Delta t$ exponent.}',
      r'\end{tabular}}', r'\end{table}']
open('results_review/tab_rate_supp.tex', 'w').write('\n'.join(L)+'\n')

# ------------------------------------------------------------------ sup:tab-marginal
def pick(sign, fac, st, law):
    return next((r for r in M if r['sign'] == sign and r['dtfac'] == fac and r['structure'] == st and r['law'] == law), None)
COARSE = 2.0   # flag resolved slopes whose levels still differ by more than this factor between h = 3e-3 and the two smallest steps
flags = []
def marg(r):
    if r is None: return '--'
    s = r['slope_w010']; v = s['sd_5_resolved_only']
    if v is None: return r'n.r.\ (%d)' % len(s['resolved_rho'])
    sp = max(x for rho, x, ok in zip(r['rho'], r['fd_spread_sd5_3smallest'], r['resolved']) if ok and 0.1-1e-9 <= rho <= 0.35+1e-9)
    cell = r'$%.3f\pm%.3f$ (%d)' % (v[0], v[1], len(s['resolved_rho']))
    if sp > COARSE:
        flags.append(sp); cell += r'$^{\mathrm{a}}$'
    return cell
L = [r'\begin{table}[t]', r'\centering\tabfont',
     r'\caption{Marginal bound on $\ln F_y$ (all five parameters unknown) in the stick window $\rho\in[0.1,0.35]$. '
     r'Fisher information from central differences with steps $h=10^{-2}$, $3\times10^{-3}$, $10^{-3}$ and $3\times10^{-4}$ (log-parameters); '
     r'a level counts as resolved when the bounds at $h=10^{-3}$ and $3\times10^{-4}$ agree within 5\%. '
     r'Exponents with $\pm2$ regression standard errors, fitted on the resolved levels only (their number in brackets; n.r.: fewer than three resolved). '
     r'Conditional exponent ($h=10^{-3}$) on all six levels. Prediction of Proposition~\ref{prop:scaling} and Corollary~\ref{cor:null}: $-m$ (conditional) and $-2m$ (marginal), both for an exact sign. '
     r'Last column: largest ratio of the marginal bounds at $h=10^{-3}$ and $3\times10^{-4}$ over the window, exact sign at $\Delta t$ / $\Delta t/2$.}',
     r'\label{sup:tab-marginal}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{@{}llccccccc@{}}', r'\toprule',
     r' & & & & \multicolumn{4}{c}{Marginal exponent} & \\', r'\cmidrule(lr){5-8}',
     r'Structure & Joint law & $m$ & Conditional, exact & Exact, $\Delta t$ & Exact, $\Delta t/2$ & $\varepsilon=10^{-4}$, $\Delta t$ & $\varepsilon=10^{-3}$, $\Delta t$ & FD spread\\',
     r'\midrule']
for st in ('lattice', 'tower'):
    for law in ('BW m=2', 'BW m=4', 'Dahl m=1', 'Dahl i=2'):
        r0 = pick('exact', 1.0, st, law)
        if r0 is None: continue
        r1 = pick('exact', 0.5, st, law)
        c = r0['slope_w010']['sd_c']
        L.append(r'%s & %s & %d & $%.3f\pm%.3f$ & %s & %s & %s & %s & %.1f / %.1f\\' % (
            st.capitalize(), LAW[law], r0['m'], c[0], c[1], marg(r0), marg(r1), marg(pick('near1e-4', 1.0, st, law)), marg(pick('smooth', 1.0, st, law)),
            r0['slope_w010']['max_spread_small_pair'], r1['slope_w010']['max_spread_small_pair']))
L += [r'\bottomrule',
      r'\multicolumn{9}{@{}l}{\footnotesize $^{\mathrm{a}}$Resolved by the criterion, but the bound at $h=3\times10^{-3}$ differs by up to a factor of %s on these levels; not a test.}' % ' and '.join('%.1f' % x for x in flags),
      r'\end{tabular}}', r'\end{table}']
open('results_review/tab_marginal_supp.tex', 'w').write('\n'.join(L)+'\n')
print(open('results_review/tab_rate_supp.tex').read()); print(open('results_review/tab_marginal_supp.tex').read())
