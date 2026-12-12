"""Supplementary Figure S8 (fig_orbit_B.pdf): rate-law penalties along the scale orbit F_y -> lambda F_y, z -> z/lambda
of the Bouc-Wen joint law, with the residual measured in units of z and in force units, the value on the true trajectory,
the elastic limit and the lambda^-2 slope. Plot code from the orbit block of novelty_figs.py at the width used in the
Supplementary Material (figure size, font sizes, line widths and label placement differ; data and computations are the
same); the PNG copy is not written. The two summary values (rms rate residual in the elastic limit and the scale factor
above which the z-unit penalty falls below its true-trajectory value) are printed.
Input: results_review/b1_orbit.json. Output: supp_figures/out/fig_orbit_B.pdf.
Run from python_twin/:  python supp_figures/figS08_fig_orbit_B.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.8                     # smaller sub- and superscripts, as in the Supplementary Material
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
INK, RED, BLUE, GRN, ORG, GRY = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22', '#8a939c'
R = 'results_review/'

d = json.load(open(R+'b1_orbit.json')); lam = np.array([r['lam'] for r in d['rows']])
Pz = np.array([r['Pz'] for r in d['rows']]); PF = np.array([r['PF'] for r in d['rows']])
f, ax = plt.subplots(figsize=(4.22, 2.95))
ax.loglog(lam[1:], Pz[1:], 'o-', color=RED, ms=3.5, label=r'residual in units of $z$')
ax.loglog(lam[1:], PF[1:], 's-', color=BLUE, ms=3.5, label='residual in force units')
ax.axhline(Pz[0], color=GRY, ls=':', lw=1); ax.text(1.6, Pz[0]*1.6, 'true trajectory (both)', color=GRY, fontsize=8)
ax.axhline(d['elastic_limit'], color=BLUE, ls='--', lw=0.8)
ax.text(1.6, d['elastic_limit']*1.6, 'elastic limit', color=BLUE, fontsize=8)
ll = np.array([10, 1000]); ax.loglog(ll, 0.15*8.0*ll**-2.0, color=RED, lw=0.6, ls='--'); ax.text(11, 0.15*8.0*11**-2*0.07, r'$\propto\lambda^{-2}$', color=RED, fontsize=8.5)
ax.set_xlabel(r'scale factor $\lambda$ ($F_y\to\lambda F_y$, $z\to z/\lambda$)'); ax.set_ylabel(r'rate penalty / mean square of $\dot z$')
ax.set_ylim(3e-6, 60); ax.legend(loc='lower left', frameon=False, fontsize=8)
print('relative rms rate residual on the orbit as lambda -> inf (z units, relative to own dz): %.3f' % np.sqrt(d['elastic_limit'])); cross = np.sqrt(PF[-1]/Pz[0]); print('z-unit penalty below the true-trajectory value for lambda > %.0f' % cross)
f.savefig(OUTD+'fig_orbit_B.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_orbit_B')
