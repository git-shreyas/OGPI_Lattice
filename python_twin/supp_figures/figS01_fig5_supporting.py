"""Supplementary Figure S1 (fig5_supporting.pdf): supporting analyses on the 12-DOF lattice. Panel (a) held-out error of
the hysteretic and the linear model class at rho = 0.5, 2 and 5 (30 noise draws, E2), panel (b) actual model-form bias
against the first-order prediction at rho = 0.75 and 2 (E3), panel (c) successful fits out of 30 for simultaneous and
regime-guided staged identification (E5). Plot code from the Fig 5 block of paper_figs.py (same data files, same
computations, same strings), redrawn at journal size for the Supplementary Material: only the figure size, font sizes,
line widths and legend placement differ.
Inputs: e2_results.json, supp_figures/data/e3_results.json, supp_figures/data/e5_results.json (the last two are not
stored elsewhere in python_twin; supp_figures/make_data.py e3|e5 recomputes them with run_e3.py and run_e5.py).
Output: supp_figures/out/fig5_supporting.pdf.
Run from python_twin/:  python supp_figures/figS01_fig5_supporting.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.8          # larger mathtext sub/superscripts (default 0.7)
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
DATA = 'supp_figures/data/'
FS = 9.0                         # base text size (pt)
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})

E2 = json.load(open('e2_results.json')); E3 = json.load(open(DATA+'e3_results.json')); E5 = json.load(open(DATA+'e5_results.json'))
f, ax = plt.subplots(1, 3, figsize=(6.40, 2.45), gridspec_kw=dict(wspace=0.52, left=0.08, right=0.995, bottom=0.17, top=0.9))
for i, r in enumerate([0.5, 2.0, 5.0]):
    for j, (c, col) in enumerate((('H', 'C2'), ('L', 'C1'))):
        v = [x['heldout'] for x in E2 if x['cls'] == c and x['rho'] == r]
        ax[0].scatter(np.full(len(v), i*3+j)+np.random.default_rng(0).uniform(-.15, .15, len(v)), v, s=7, c=col, alpha=.6, lw=0.4, label=('hysteretic model' if c == 'H' else 'linear model') if i == 0 else None)
ax[0].set_yscale('log'); ax[0].set_xticks([.5, 3.5, 6.5]); ax[0].set_xticklabels([r'$\rho$=0.5', r'$\rho$=2', r'$\rho$=5']); ax[0].set_ylabel('held-out relative error'); ax[0].set_title('(a) model class (30 noise draws)', fontsize=FS)
ax[0].legend(loc='lower right', bbox_to_anchor=(1.0, 0.5), fontsize=8, handletextpad=0.1, borderpad=0.3, labelspacing=0.3, markerscale=1.5); ax[0].grid(alpha=.3, which='both')
for rho, c, mk in ((0.75, 'C0', 'o'), (2.0, 'C3', 's')):
    pr = [np.linalg.norm(x['pred']) for x in E3 if x['rho'] == rho]; ac = [np.linalg.norm(x['act']) for x in E3 if x['rho'] == rho]
    ax[1].loglog(pr, ac, mk+'-', c=c, ms=4, label=r'$\rho$=%g' % rho)
ax[1].plot([1e-5, 1], [1e-5, 1], 'k--', lw=.8); ax[1].set_xlabel('first-order predicted bias'); ax[1].set_ylabel('actual bias'); ax[1].set_title('(b) model-form bias', fontsize=FS)
ax[1].legend(loc='upper left', borderpad=0.3, labelspacing=0.3); ax[1].grid(alpha=.3, which='both')
lab = ['simultaneous', 'staged']; succ = [sum(max(abs(np.array(x['err']))) < 0.05 for x in E5 if x['method'] == m_) for m_ in lab]
ax[2].bar(lab, succ, color=['C1', 'C2'], width=0.7); ax[2].set_ylim(0, 30); ax[2].set_ylabel('successful fits / 30'); ax[2].set_title('(c) regime-guided staging', fontsize=FS)
for i, s_ in enumerate(succ): ax[2].text(i, s_-.8, '%d/30' % s_, ha='center', va='top', color='w', fontsize=FS)
f.savefig(OUTD+'fig5_supporting.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig5_supporting')
