"""Supplementary Figure S3 (fig_mc_crlb.pdf): Monte Carlo fits of the Bouc-Wen parameters of the 12-DOF lattice against
the Cramer-Rao lower bound; top row, errors in ln s_b and ln kappa of the 30 fits at rho = 0.5, 2 and 5 with the 95 %
CRLB ellipse (converged fits: cost below 1.5 times the noise floor); bottom, estimator efficiency (empirical standard
deviation of the converged fits over the CRLB) for the five parameters. Plot code from the fig_mc_crlb block of
paper_figs2.py at journal size (full text width); the figure size, font sizes, line widths and legend placement differ,
and the four panels are arranged as three on top and the efficiency panel below (1 x 4 in paper_figs2.py). The Fisher
information at rho = 0.5 and 2 is summed from e1_F.npy; the one at rho = 5 is read from supp_figures/data/fim_rho5.npy
(paper_figs2.py opens fim_rho5.npy, which is not in python_twin/). The converged counts and efficiency ratios are printed.
Inputs: e2_results.json, e1_F.npy, supp_figures/data/fim_rho5.npy.
Output: supp_figures/out/fig_mc_crlb.pdf.
Run from python_twin/:  python supp_figures/figS03_fig_mc_crlb.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib.patches import Ellipse
from og_nn import *
_mt.SHRINK_FACTOR = 0.8
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
E2 = json.load(open('e2_results.json')); F1 = np.load('e1_F.npy'); LAY = [0, 4, 8, 10, 6]
Fs = {0.5: F1[0, 3][LAY].sum(0), 2.0: F1[0, 7][LAY].sum(0), 5.0: np.load('supp_figures/data/fim_rho5.npy')}
floor = 0.5*5*801; PN = [r'$\ln s_c$', r'$\ln s_b$', r'$\ln\kappa$', r'$\ln F_y$', r'$\ln\xi$']
f = plt.figure(figsize=(6.55, 4.75))
gs = f.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.62, wspace=0.55, left=0.09, right=0.965, top=0.9, bottom=0.08)
ax = [f.add_subplot(gs[0, k]) for k in range(3)] + [f.add_subplot(gs[1, :])]
for k, r in enumerate((0.5, 2.0, 5.0)):
    R = [x for x in E2 if x['cls'] == 'H' and x['rho'] == r]; ok = np.array([x['cost'] < 1.5*floor for x in R])
    sc = 1.0 if r < 1 else 1e3
    Th = (np.array([x['theta'] for x in R])-THETA_NOM)*sc; C = np.linalg.pinv(Fs[r])[np.ix_([1, 2], [1, 2])]*sc**2
    ax[k].scatter(Th[ok, 1], Th[ok, 2], s=9, c='C0', label='converged fits'); ax[k].scatter(Th[~ok, 1], Th[~ok, 2], s=16, marker='x', c='C3', label='failed fits')
    ev, V = np.linalg.eigh(C); ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax[k].add_patch(Ellipse((0, 0), 2*np.sqrt(5.991*ev[1]), 2*np.sqrt(5.991*ev[0]), angle=ang, fill=False, ec='k', lw=1.2, label='95% CRLB'))
    lim = 4*np.sqrt(np.diag(C)).max(); ax[k].set_xlim(-lim, lim); ax[k].set_ylim(-lim, lim)
    ax[k].set_title(r'$\rho=%g$ (%d/30 converged)' % (r, ok.sum()), fontsize=FS); ax[k].set_xlabel(r'error $\ln s_b$' + ('' if sc == 1 else r' [$\times10^{-3}$]'), fontsize=FS); ax[k].grid(alpha=.3)
    if sc != 1: ax[k].set_ylabel(r'[$\times10^{-3}$]', fontsize=8.5)
    print('rho=%g converged %d/30' % (r, ok.sum()))
ax[0].set_ylabel(r'error $\ln\kappa$')
h, l = ax[0].get_legend_handles_labels()
f.legend(h, l, loc='upper center', bbox_to_anchor=(0.54, 1.005), ncol=3, frameon=False, columnspacing=2.0)
for i, r in enumerate((0.5, 2.0, 5.0)):
    R = [x for x in E2 if x['cls'] == 'H' and x['rho'] == r and x['cost'] < 1.5*floor]; Th = np.array([x['theta'] for x in R])-THETA_NOM
    ratio = Th.std(0, ddof=1)/np.sqrt(np.diag(np.linalg.pinv(Fs[r])))
    print('rho=%g ratio' % r, np.round(ratio, 3))
    ax[3].plot(range(5), ratio, 'o-', ms=5, label=r'$\rho=%g$' % r)
ax[3].axhline(1, c='k', lw=.8); ax[3].set_yscale('log'); ax[3].set_xticks(range(5)); ax[3].set_xticklabels(PN, fontsize=8.5)
ax[3].set_ylabel('empirical std / CRLB'); ax[3].set_title('estimator efficiency', fontsize=FS); ax[3].legend(loc='upper right'); ax[3].grid(alpha=.3, which='both')
f.savefig(OUTD+'fig_mc_crlb.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_mc_crlb')
