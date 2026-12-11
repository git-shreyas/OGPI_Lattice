"""Figure 12 of the paper (fig7_softpinn.pdf): soft-penalty PINN at rho = 2. Panels (a) and (b) show representative runs
(identified ln F_y and equation-of-motion residual during training); panel (c) shows the held-out error of all runs.
Plot code from plot_pinn_paper.py at journal size. True-law runs are scored with the Bouc-Wen law
(results_review/reeval_truelaw.json, written by reeval_truelaw.py) instead of the stored scores.
Inputs: results_softpinn/pinn*.json (the files named below), results_review/reeval_truelaw.json, results_o4_main.json.
Output: paper_figures/out/fig7_softpinn.pdf.
Run from python_twin/:  python paper_figures/fig12_fig7_softpinn.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300})
# True-law runs are re-scored with the Bouc-Wen law (reeval_truelaw.py); the stored scores used the closure law
CORR = {(q['file'], q['seed']): q['bw'] for q in json.load(open('results_review/reeval_truelaw.json'))}
def L(f):
    d = json.load(open(f if f.startswith('results') else 'results_softpinn/' + f)); stem = os.path.basename(f)[:-5]
    for q in d:
        if (stem, q['seed']) in CORR: q['heldout'] = CORR[(stem, q['seed'])]['heldout']; q['x2amp'] = CORR[(stem, q['seed'])]['x2amp']
    return d
ADAM = {'weights 1:1:1:1': 'pinn_base_s0.json', 'physics x10': 'pinn_phys10_s0.json', 'physics x100': 'pinn_phys100_s0.json',
        'physics x1000': 'pinn_phys1000_s0.json', r'x100, $F_y$ bounded': 'pinn_phys100b_s0.json', 'x100, true law': 'pinn_oracle100_s0.json'}
REF = {'x1, causal + L-BFGS': 'pinn2_causal1_s0.json', 'x100, L-BFGS only': 'pinn2_lbfgs100_s0.json',
       'x100, causal + L-BFGS': 'pinn2_causal100_s0.json', 'x100, causal + L-BFGS, true law': 'pinn2_causal100_truelaw_s0.json'}
S12 = L('pinn_phys100_s12.json'); OG = [x for x in json.load(open('results_o4_main.json')) if x['rho'] == 2.0 and x['method'] == 'nn']
ADAPT = {'LRA + L-BFGS, seed 0': 'pinn3_lra_s0.json', 'LRA + L-BFGS, seed 1': 'pinn3_lra_s1.json', 'LRA + L-BFGS, seed 2': 'pinn3_lra_s2.json',
         'LRA + L-BFGS, true law': 'pinn3_lra_truelaw_s0.json', 'GNB + L-BFGS': 'pinn3_gn_s0.json'}
ACOLS = ['#2e86c1', '#5dade2', '#85c1e9', '#117a65', '#16a085']
GREYS = plt.cm.Greys(np.linspace(0.35, 0.85, len(ADAM))); COLS = ['#e67e22', '#8e44ad', '#c0392b', '#1a5276']
def xy(r, key):
    h = r['hist']; x = [p['it'] + (20000 if p.get('phase') == 'lbfgs' else 0) for p in h]; return np.array(x), np.array([p[key] for p in h])

FUC = ['pinn4_fyscaled_rho2.json', 'pinn4_fyscaled_rho2_s1.json', 'pinn4_fyscaled_rho2_s2.json']
FUT = ['pinn4_truelaw_fyscaled_rho2.json', 'pinn4_truelaw_fyscaled_rho2_s1.json', 'pinn4_truelaw_fyscaled_rho2_s2.json']
SHOW = [(r'Adam, $\times$100', 'pinn_phys100_s0.json', '0.55', '-'), (r'causal + L-BFGS, $\times$100', 'pinn2_causal100_s0.json', '#c0392b', 'o-'),
        ('causal + L-BFGS, true law, seeds 0-2', ['pinn4_truelaw_rho2_a.json', 'pinn4_truelaw_rho2_b.json'], '#8e44ad', 'o-'),
        ('LRA + L-BFGS', 'pinn3_lra_s0.json', '#2e86c1', 's--'), ('LRA + L-BFGS, true law', 'pinn3_lra_truelaw_s0.json', '#5dade2', 's--'),
        ('GNB + L-BFGS', 'pinn3_gn_s0.json', '#16a085', 's--'),
        ('rate residual in force units, seeds 0-2', FUC, '#e67e22', 'd-'), ('rate residual in force units, true law, seeds 0-2', FUT, '#b9770e', 'd-'),
        (r'causal, $\epsilon$ fixed at 0.1 / 1, true law', ['pinn4_truelaw_eps0.1_rho2.json', 'pinn4_truelaw_eps1_rho2.json'], '#7f8c8d', 'v:')]
def runs(f): return sum((L(x) for x in f), []) if isinstance(f, list) else L(f)
FW, FH = 468.0, 430.0   # journal layout in pt: (a)(b) on top, (c) full width below, legend at the bottom
fig = plt.figure(figsize=(FW/72, FH/72))
def AX(l, b, w, h): return fig.add_axes([l/FW, b/FH, w/FW, h/FH])
ax = [AX(40, 279, 182, 132), AX(278, 279, 182, 132), AX(52, 126, 408, 100)]; LAX = AX(0, 4, FW, 63); LAX.axis('off')
for k, key in enumerate(('lnFy_err', 'eom')):
    a = ax[k]
    for lab, f, c, ls in SHOW:
        for j, r in enumerate(runs(f)):
            x, y = xy(r, key); a.plot(x, y, ls, c=c, ms=2.6, lw=1.3, label=lab if j == 0 else None)
    a.axvspan(20000, 25500, color='#eef2f7', zorder=0); a.text(22750, -1.0 if k == 0 else 0.97, 'L-BFGS', transform=a.transData if k == 0 else a.get_xaxis_transform(), ha='center', va='center' if k == 0 else 'top', fontsize=8.5, color='0.35')  # (a): centred between the -2 and 0 gridlines
    a.set_xlim(0, 25500); a.set_xticks([0, 10000, 20000]); a.set_xlabel('iteration (Adam 0–20 000, then L-BFGS 5000)'); a.grid(alpha=.3, which='both')
ax[0].axhline(0, c='k', lw=0.8); ax[0].axhline(np.median([x['lnFy_err'] for x in OG]), c='#2e7d32', lw=2, ls='--', label='operator-guided closure (median)')
for v, t in ((np.log(30), r'30$\times$'), (np.log(100), r'100$\times$')):
    ax[0].axhline(v, c='0.6', lw=0.6, ls='--'); ax[0].text(300, v - 0.03, t, fontsize=8.5, color='0.4', va='top')  # labels under their lines: original y-limits kept
ax[0].set_ylabel(r'$\ln F_y$ error'); ax[0].set_title(r'(a) Identified slip load during training')
ax[1].set_yscale('log'); ax[1].set_ylim(1e-4, 3e2); ax[1].set_ylabel('scaled EOM residual (mean square)'); ax[1].yaxis.set_label_coords(-0.205, 0.43); ax[1].set_title('(b) Equation-of-motion residual')
FU = [x['heldout'] for x in runs(FUC + ['pinn4_fyscaled10_rho2.json', 'pinn4_fyscaled1000_rho2.json'])]
FUTL = [x['heldout'] for x in runs(FUT + ['pinn4_truelaw_data0.5_fyscaled_rho2.json', 'pinn4_truelaw_data2_fyscaled_rho2.json'])]
EPS = [x['heldout'] for x in runs(['pinn4_truelaw_eps0.1_rho2.json', 'pinn4_truelaw_eps1_rho2.json'])]
TL = [r['heldout'] for r in runs(['pinn4_truelaw_rho2_a.json', 'pinn4_truelaw_rho2_b.json'])]
groups = [('closure\n(5 seeds)', [x['heldout'] for x in OG], '#2e7d32'),
          ('PINN\nAdam\n(8 runs)', [L(f)[0]['heldout'] for f in ADAM.values()] + [r['heldout'] for r in S12], '0.45'),
          ('PINN\ncausal /\nL-BFGS\n(%d runs)' % (len(REF)+len(TL)-1+len(EPS)), [L(f)[0]['heldout'] for f in REF.values() if 'truelaw' not in f] + TL + EPS, '#c0392b'),
          ('PINN\nadaptive\nweights\n(5 runs)', [L(f)[0]['heldout'] for f in ADAPT.values()], '#2e86c1'),
          ('PINN\nforce-unit\nclosure\n(5 runs)', FU, '#e67e22'), ('PINN\nforce-unit\ntrue law\n(5 runs)', FUTL, '#b9770e')]
rng = np.random.default_rng(0)
for i, (lab, v, c) in enumerate(groups):
    ax[2].scatter(i + rng.uniform(-.12, .12, len(v)), v, s=30, c=c, alpha=.85, edgecolors='white', lw=.5)
ax[2].set_yscale('log'); ax[2].set_xticks(range(len(groups))); ax[2].set_xticklabels([g[0] for g in groups], fontsize=8.5); ax[2].set_xlim(-.5, len(groups)-.5)
ax[2].set_ylabel('held-out relative error\n(exact operator)'); ax[2].yaxis.set_label_coords(-0.075, 0.5); ax[2].set_title(r'(c) Held-out error at $\rho=2$'); ax[2].grid(alpha=.3, which='both')
h, l = ax[0].get_legend_handles_labels(); LAX.legend(h, l, loc='center', ncol=2, fontsize=8.5, frameon=False, handlelength=2.0, columnspacing=1.2, borderaxespad=0, labelspacing=0.3)
fig.savefig(OUT + 'fig7_softpinn.pdf', bbox_inches='tight', pad_inches=0.02); print('saved fig7_softpinn')
