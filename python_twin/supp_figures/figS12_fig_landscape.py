"""Supplementary Figure S12 (fig_landscape.pdf): noise-free cost landscape of the tower in the plane of the slip
load ln F_y and the joint stiffness ln kappa (sigma_b held fixed) at rho = 0.35, 0.75 and 2, with the 1, 3 and 10 sigma
contours and the flat direction a e_Fy - m v predicted by Corollary 1. Plot code of Fig. L in fig_explain.py, redrawn
at journal size (figure size, font sizes, colour bar and legend placement, contour labels restored by hand where the
automatic placement drops them); the data, computations and strings are unchanged.
Input: results_explain/landscape_tower.json.
Output: supp_figures/out/fig_landscape.pdf.
Run from python_twin/:  python supp_figures/figS12_fig_landscape.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib.ticker import FixedLocator
_mt.SHRINK_FACTOR = 0.86   # this figure has second-level subscripts (y in e_{F_y}); 0.86^2 keeps them >= 6.5 pt
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
BLUE = '#1f5fa8'
KAP = 4.0; a = KAP/(1+KAP); m = 2   # constants of fig_explain.py
LS = json.load(open('results_explain/landscape_tower.json'))
f = plt.figure(figsize=(7.2, 3.3))
gs = f.add_gridspec(2, 3, height_ratios=[1.0, 0.045], hspace=0.72, wspace=0.40)
ax = [f.add_subplot(gs[0, k]) for k in range(3)]; cax = f.add_subplot(gs[1, :])
for k, rho in enumerate(('0.35', '0.75', '2.0')):
    g = np.array(LS[rho]['g']); C = np.array(LS[rho]['chi2']); X, Y = np.meshgrid(g, g)
    cs = ax[k].contourf(X, Y, np.log10(C+1e-3), levels=np.linspace(-1, 6, 29), cmap='magma_r', extend='both')
    cl = ax[k].contour(X, Y, C, levels=[1, 9, 100], colors=['w', 'w', 'w'], linewidths=[1.2, 0.8, 0.55]); lab = ax[k].clabel(cl, fmt={1: r'1$\sigma$', 9: r'3$\sigma$', 100: r'10$\sigma$'}, fontsize=7.5)
    L = g.max(); FMT = {1: r'1$\sigma$', 9: r'3$\sigma$', 100: r'10$\sigma$'}
    for lev, segs in zip([1, 9, 100], cl.allsegs):   # at journal size auto-placement drops some labels: restore them by hand
        if not any(tx.get_text() == FMT[lev] for tx in lab):
            pts = [tuple(sg[len(sg)//2]) for sg in segs if np.ptp(sg[:, 1]) >= 0.1*L]
            pts = sorted(pts, key=lambda p_: np.hypot(*p_))[:1]   # one label (segment nearest the star) avoids clashes with the 10-sigma labels
            if pts: lab = lab + ax[k].clabel(cl, levels=[lev], fmt=FMT, fontsize=7.5, manual=pts)
    for tx in lab:   # a label placed on the reference star would be hidden by it: shift it sideways
        x0, y0 = tx.get_position()
        if np.hypot(x0, y0) < 0.1*L: tx.set_position((x0 + 0.17*L, y0))
    L = g.max(); d = np.array([a, -m]); d = d/np.abs(d).max()*L
    ax[k].plot([-d[0], d[0]], [-d[1], d[1]], c=BLUE, ls='--', lw=1.1, label=r'predicted flat direction $a\,\mathbf{e}_{F_y}-m\,\mathbf{v}$ (Cor. 1)')
    ax[k].plot(0, 0, 'w*', ms=8, mec='k', mew=0.7); ax[k].set_xlabel('step along $\\mathbf{e}_{F_y}$\n(change of $\\ln F_y$)'); (ax[k].set_ylabel('change of $\\ln\\kappa$\n($\\sigma_b$ held fixed exactly)') if k == 0 else None)
    ax[k].set_title(r'(%s) $\rho=%s$, window $\pm%g$' % ('abc'[k], rho, L))
    tk = [-L, -L/2, 0, L/2, L]; ax[k].yaxis.set_major_locator(FixedLocator(tk))
    if k < 2: ax[k].xaxis.set_major_locator(FixedLocator(tk))
    else: ax[k].xaxis.set_major_locator(FixedLocator([-L, 0, L])); ax[k].xaxis.set_minor_locator(FixedLocator([-L/2, L/2]))   # 5 labels would collide
    if k == 0: hl = ax[k].get_legend_handles_labels()
cb = f.colorbar(cs, cax=cax, orientation='horizontal')
cax.legend(*hl, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -5.2), frameon=False, handlelength=2.2)
cb.set_ticks(np.arange(-1, 7)); cb.set_label(r'$\log_{10}\,\Delta\chi^2$ (noise-free cost, 5 sensors, 3% noise)')
f.savefig(OUTD+'fig_landscape.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_landscape')
