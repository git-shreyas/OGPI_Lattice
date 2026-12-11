"""Figure 7 of the paper (fig3_maps_conditioning.pdf): record length x activation ratio maps of std(ln F_y) and Fisher
conditioning. Plot code from paper_figs.py (Fig. 3 block) at journal size; load only.
Inputs: o2_map.json, cond_results.json. Output: paper_figures/out/fig3_maps_conditioning.pdf.
Run from python_twin/:  python paper_figures/fig07_fig3_maps_conditioning.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.8          # larger mathtext sub/superscripts (default 0.7)
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
FS = 9.0                         # base text size (pt)
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
MAP = json.load(open('o2_map.json'))
def save(f, name): f.savefig(OUT+name+'.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)

TS = [1.0, 2.0, 4.0, 8.0]; COND = json.load(open('cond_results.json'))
f = plt.figure(figsize=(7.33, 4.6))
gs = f.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.62, wspace=0.3)
ax = [f.add_subplot(gs[0, 0]), f.add_subplot(gs[0, 1]), f.add_subplot(gs[1, 0])]
for k, (law, name) in enumerate((('2.0', 'Bouc–Wen $n=2$'), ('-1.0', 'Dahl $i=1$'))):
    Z = np.array([[MAP[law][str(T)][str(r)][3] for r in RH] for T in TS])
    im = ax[k].imshow(np.log10(Z), aspect='auto', origin='lower', cmap='viridis_r', vmin=-3.7, vmax=1.7)
    ax[k].contour(np.log10(Z), levels=[np.log10(0.03)], colors='w', linewidths=1.6)
    ax[k].set_xticks(range(10)); ax[k].set_xticklabels([('%g' % r) for r in RH], rotation=70, fontsize=8.5)
    ax[k].set_yticks(range(4)); ax[k].set_yticklabels(['1', '2', '4', '8']); ax[k].set_xlabel(r'$\rho$'); ax[k].set_ylabel('record length $T$ [s]')
    ax[k].set_title('(%s) $\\log_{10}$ std$(\\ln F_y)$, %s' % ('ab'[k], name), fontsize=FS)
cb = plt.colorbar(im, ax=ax[1], fraction=.05); cb.set_ticks([-3, -2, -1, 0, 1])
for name, c in (('BW n=2', 'C0'), ('BW n=4', 'C3'), ('Dahl i=1', 'C2'), ('Dahl i=2', 'C1')):
    ax[2].loglog(RH, COND[name]['kappa'], 'o-', ms=3, c=c, label=name.replace('BW', 'Bouc–Wen'))
ax[2].set_xlabel(r'$\rho$'); ax[2].set_ylabel(r'condition number $\kappa(\mathbf{F})$'); ax[2].set_title('(c) Fisher conditioning', fontsize=FS)
# legend of (c) beside the panel (free bottom-right cell)
ax[2].legend(loc='center left', bbox_to_anchor=(1.04, 0.5), frameon=False); ax[2].grid(alpha=.3, which='both')
ax[2].set_yticks([10.0**e for e in (3, 5, 7, 9, 11, 13)])  # decade ticks 1e3 ... 1e13
save(f, 'fig3_maps_conditioning')
print('saved fig3_maps_conditioning')
