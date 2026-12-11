"""Figure 6 of the paper (fig2_identifiability.pdf): Cramer-Rao bounds against the activation ratio and the scaling law.
Plot code from paper_figs.py (Fig. 2 block) at journal size; load and pinv/polyfit post-processing only.
Inputs: e1_F.npy, o2_dahl.json. Output: paper_figures/out/fig2_identifiability.pdf.
Run from python_twin/:  python paper_figures/fig06_fig2_identifiability.py"""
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
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); LAY = [0, 4, 8, 10, 6]
PN = [r'$\ln s_c$', r'$\ln s_b$', r'$\ln\kappa$', r'$\ln F_y$', r'$\ln\xi$']
F1 = np.load('e1_F.npy'); DAHL = json.load(open('o2_dahl.json'))
def save(f, name): f.savefig(OUT+name+'.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)

def sd_all(F): return np.array([np.sqrt(np.diag(np.linalg.pinv(F[b][LAY].sum(0)))) for b in range(10)])
def sdc(Fs): return np.array([1/np.sqrt(F[3, 3]) for F in Fs])
f, ax = plt.subplots(1, 2, figsize=(7.5, 3.3), gridspec_kw=dict(wspace=0.32))
S = sd_all(F1[0])
for k in range(5): ax[0].loglog(RH, S[:, k], 'o-', ms=3, label=PN[k])
ax[0].axvspan(0.1, 0.75, color='0.92', zorder=0); ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel('CRLB std (log-parameter)')
ax[0].set_title('(a) Cramér–Rao bounds, Bouc–Wen $n=2$'); ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, columnspacing=1.2, handlelength=1.5); ax[0].grid(alpha=.3, which='both')
curves = [('Bouc–Wen $n=2$', sdc([F1[0, b][LAY].sum(0) for b in range(10)]), 'C0', 2), ('Bouc–Wen $n=4$', sdc([F1[1, b][LAY].sum(0) for b in range(10)]), 'C3', 4),
          ('Dahl $i=1$', np.array(DAHL['-1.0']['sdc']), 'C2', 1), ('Dahl $i=2$', np.array(DAHL['-2.0']['sdc']), 'C1', 1)]
w = (RH >= 0.1) & (RH <= 0.75)
for name, s, c, mm in curves:
    p = np.polyfit(np.log(RH[w]), np.log(s[w]), 1); ax[1].loglog(RH, s, 'o-', c=c, ms=3, label='%s: slope %.2f (pred. $-%d$)' % (name, p[0], mm))
ax[1].axvspan(0.1, 0.75, color='0.92', zorder=0); ax[1].set_xlabel(r'$\rho$'); ax[1].set_ylabel(r'std$(\ln F_y\,|\,$others known$)$')
ax[1].set_title(r'(b) scaling law $\propto\rho^{-m}$'); ax[1].grid(alpha=.3, which='both')
# legends of (a) and (b) below the panels so that they do not cover the curves
ax[1].legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=1, frameon=False, handlelength=1.5)
save(f, 'fig2_identifiability')
print('saved fig2_identifiability')
