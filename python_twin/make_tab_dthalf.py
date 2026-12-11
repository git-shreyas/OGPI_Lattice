"""Round-5 review, item 7: supplementary table comparing the deliverables at the identification step and at half of it.
Input results_review/dthalf_summary.json (sum_dt_half.py). Run from python_twin/:  python make_tab_dthalf.py
-> results_review/tab_dthalf_supp.tex"""
import os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open('results_review/dthalf_summary.json'))
f2 = lambda x: '--' if x is None else '%.2f' % x
LAW = {'BW m=2': 'Bouc--Wen $m=2$', 'BW m=4': 'Bouc--Wen $m=4$', 'Dahl m=1': 'Dahl $m=1$', 'Dahl i=2': 'Dahl $i=2$'}
L = []
L.append(r'\begin{table}[t]')
L.append(r'\centering\tabfont')
L.append(r'\caption{Deliverables at the identification time step $\Delta t$ and at $\Delta t/2$ (data step halved with it; smoothing $\varepsilon=10^{-3}$ fixed, so that $v_0$ doubles; amplitudes and noise as before; fixed $v_0$ in Table~\ref{sup:tab-rate}). (a) Stick-window exponent of $\mathrm{sd}(\ln F_y\,|\,\text{others})$ on $\rho\in[0.1,0.75]$ ($\pm2$ regression standard errors) and range of $m^2\lambda/I_\kappa$ on that window. (b) Interpolated Fisher bracket $[\rho_F(0.1),\rho_F(0.01)]$, detectability boundary $\rho_{\mathrm{lin}}$ at thresholds 1.5 and $c^\ast$ (median of five realisations), and the prediction $\rho_F^\kappa(\tau^\ast)$ of Corollary~\ref{cor:thr} at $c^\ast$. Each cell: $\Delta t$ / $\Delta t/2$.}')
L.append(r'\label{sup:tab-dthalf}')
L.append(r'\resizebox{\textwidth}{!}{%')
L.append(r'\begin{tabular}{@{}llccccc@{}}')
L.append(r'\toprule')
L.append(r'\multicolumn{7}{@{}l}{\emph{(a) Stick-window exponent}}\\')
L.append(r'Structure & Joint law & Exponent & $m^2\lambda/I_\kappa$ & & & \\')
L.append(r'\midrule')
rat = {(r['structure'], r['law']): r for r in S['ratio']}
for e in S['exponents']:
    r = rat.get((e['structure'], e['law']))
    ex0 = '--' if e['slope_dt'] is None else r'$%.2f\pm%.2f$' % (e['slope_dt'], e['se2_dt'])
    if e['slope_dt'] is None and e['law'] == 'Dahl i=2':   # Delta-t value from the paper's Table tab:stick (stored Python result)
        ex0 = r'$-1.09\pm0.04$$^{\mathrm{a}}$'
    rr = '--' if r is None else '%.2f--%.2f / %.2f--%.2f' % (min(r['ratio_dt']), max(r['ratio_dt']), min(r['ratio_dthalf']), max(r['ratio_dthalf']))
    L.append(r'%s & %s & %s / $%.2f\pm%.2f$ & %s & & & \\' % (e['structure'].capitalize(), LAW[e['law']], ex0, e['slope_dthalf'], e['se2_dthalf'], rr))
L.append(r'\midrule')
L.append(r'\multicolumn{7}{@{}l}{\emph{(b) Brackets and detectability boundaries}}\\')
L.append(r'Structure & Joint law & Bracket, interp. & $\rho_{\mathrm{lin}}$ at 1.5 & $\rho_{\mathrm{lin}}$ at $c^\ast$ & Prediction at $c^\ast$ & \\')
L.append(r'\midrule')
for b in S['boundaries']:
    d, h = b['dt'], b['dthalf']
    L.append(r'%s & %s & $[%s,%s]$ / $[%s,%s]$ & %s / %s & %s / %s & %s / %s & \\' % (
        b['structure'].capitalize(), LAW[b['law']], f2(d['bracket_interp'][0]), f2(d['bracket_interp'][1]), f2(h['bracket_interp'][0]), f2(h['bracket_interp'][1]),
        f2(d['rho_lin_1p5']), f2(h['rho_lin_1p5']), f2(d['rho_lin_cstar']), f2(h['rho_lin_cstar']),
        r'$<0.1$' if d['pred_cstar'] is None else f2(d['pred_cstar']), r'$<0.1$' if h['pred_cstar'] is None else f2(h['pred_cstar'])))
L.append(r'\bottomrule')
L.append(r'\multicolumn{7}{@{}l}{\footnotesize $^{\mathrm{a}}$$\Delta t$ value for Dahl $i=2$ from Table~\ref{tab:stick}.}')
L.append(r'\end{tabular}}')
L.append(r'\end{table}')
open('results_review/tab_dthalf_supp.tex', 'w').write('\n'.join(L)+'\n')
print('\n'.join(L))
