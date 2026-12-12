"""Supplementary Figure S2 (fig4_mac.pdf): MAC-based regime detection on the 12-DOF lattice. Panels (a) and (b) subspace
MAC between the two dominant left singular vectors of the deviatoric response D = Y(theta) - Y(F_y = 1e7) over the ten
amplitude ratios rho, with the exhaustive k = 3 medoid clusters marked by white lines, for Bouc-Wen n = 2 and Dahl i = 1;
panel (c) deviatoric response share ||D||/||Y|| against rho with the 3 % noise floor. Plot code from the Fig 4 block of
paper_figs.py (same data files, same computations, same strings), redrawn at journal size for the Supplementary
Material: only the figure size, axes placement, font sizes, line widths and legend/annotation placement differ.
The Dahl i = 1 curve in panel (c) is, as in paper_figs.py, the list of ten values written in the plot code, because
o2_dahl.json holds no 'dev' entry. These are ||D||/||Y|| for Dahl i = 1 rounded to two significant figures; the code
computes them with run_o2_dahl.work, and supp_figures/make_data.py e6 prints them (and run_o2_dahl.py prints them as the
deviatoric energy fraction).
Inputs: supp_figures/data/e6_results.json (not stored elsewhere in python_twin; supp_figures/make_data.py e6 recomputes
it), o2_dahl.json. Output: supp_figures/out/fig4_mac.pdf.
Run from python_twin/:  python supp_figures/figS02_fig4_mac.py"""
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
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
DAHL = json.load(open('o2_dahl.json'))
TK = 7.6                         # tick-label size for the 10-entry rho axes of the MAC matrices

E6 = json.load(open(DATA+'e6_results.json'))
f = plt.figure(figsize=(6.6, 2.6))
W, H = 6.6, 2.6; sz = 1.52                            # image side [in]
y0 = 0.42/H; ax = [f.add_axes([0.40/W, y0, sz/W, sz/H]), f.add_axes([2.30/W, y0, sz/W, sz/H]),
                   f.add_axes([4.92/W, y0-0.08/H, 1.62/W, (sz+0.30)/H])]
cax = f.add_axes([(2.30+sz+0.07)/W, y0, 0.09/W, sz/H])   # colorbar height = image height
for k, (M, lab, name) in enumerate(((np.array(E6['MAC']), E6['labels'], 'Bouc–Wen $n=2$'), (np.array(DAHL['-1.0']['MAC']), DAHL['-1.0']['labels'], 'Dahl $i=1$'))):
    im = ax[k].imshow(M, vmin=.5, vmax=1, cmap='viridis'); lab = np.array(lab)
    for i in range(1, 10):
        if lab[i] != lab[i-1]: ax[k].axhline(i-.5, c='w', lw=1.5); ax[k].axvline(i-.5, c='w', lw=1.5)
    ax[k].set_xticks(range(10)); ax[k].set_xticklabels(['%g' % r for r in RH], rotation=90, fontsize=TK); ax[k].set_yticks(range(10)); ax[k].set_yticklabels(['%g' % r for r in RH], fontsize=TK)
    ax[k].tick_params(length=2.5, pad=2)
    ax[k].set_title('(%s) MAC, %s' % ('ab'[k], name), fontsize=FS)
cb = plt.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=8.5)
ax[2].semilogy(RH, E6['dev'], 'o-', ms=3.5, label='Bouc–Wen $n=2$'); ax[2].semilogy(RH, DAHL['-1.0'].get('dev', [np.nan]*10) if 'dev' in DAHL['-1.0'] else [1.4e-2, 4.0e-2, 8.2e-2, 1.3e-1, 2.1e-1, 3.1e-1, 6.9e-1, 1.1, 2.0, 2.7], 's-', ms=3.5, label='Dahl $i=1$')
ax[2].set_xscale('log'); ax[2].axhline(0.03, c='0.5', ls='--', lw=1)
ax[2].text(8.0, 0.025, 'noise floor 3 %', fontsize=8, color='0.35', ha='right', va='top')
ax[2].set_xlabel(r'$\rho$'); ax[2].set_ylabel(r'$\|\mathbf{D}\|/\|\mathbf{Y}\|$'); ax[2].set_title('(c) deviatoric response share', fontsize=FS)
ax[2].legend(loc='lower right', fontsize=8, handlelength=1.4, handletextpad=0.4, borderpad=0.3, labelspacing=0.3, borderaxespad=0.3); ax[2].grid(alpha=.3, which='both')
f.savefig(OUTD+'fig4_mac.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig4_mac')
