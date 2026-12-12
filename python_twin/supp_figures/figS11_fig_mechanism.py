"""Supplementary Figure S11 (fig_mechanism.pdf): mechanism behind the joint-parameter degeneracy on the tower
(Lemma 1). Panels (a)-(b) compare the joint-induced response D with the scaled sensitivities -s_F/m and -s_v/a at the
top sensor of T5 for rho = 0.2 (stick) and rho = 2 (slip); panel (c) gives their correlations and size ratios across
activation levels; panels (d)-(g) show the residual of the best linear fit against the noise band at rho = 0.5, 0.75,
1 and 1.5. Plot code of Fig. M in fig_explain.py, redrawn at journal size (figure size, font sizes, line widths,
four-row panel arrangement, legend and annotation placement); the data, computations and strings are unchanged.
Inputs: results_explain/sens_tower.npz, results_explain/linres_tower.json.
Output: supp_figures/out/fig_mechanism.pdf.
Run from python_twin/:  python supp_figures/figS11_fig_mechanism.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib.ticker import FixedLocator
_mt.SHRINK_FACTOR = 0.8          # sub- and superscript size relative to the base text (matplotlib default 0.7)
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
BLUE, RED, GRN, ORG, INK = '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#1d2733'
KAP = 4.0; a = KAP/(1+KAP); m = 2; fs = 200.0   # constants of fig_explain.py; fs = sampling rate [Hz]
Z = np.load('results_explain/sens_tower.npz'); RH = list(Z['rhos'])

f = plt.figure(figsize=(7.1, 9.35))
G = f.add_gridspec(2, 1, height_ratios=[2.7, 2.4], hspace=0.25); gT = G[0].subgridspec(2, 1, hspace=1.22)
gA = gT[0].subgridspec(1, 2, wspace=0.40); gD = G[1].subgridspec(2, 2, hspace=0.72, wspace=0.40)
t = np.arange(Z['D'].shape[2])/fs; w = (t > 1.6) & (t < 4.6); ch = -1; CT = []
for k, rho in enumerate((0.2, 2.0)):
    i = RH.index(rho); D, sF, sv = Z['D'][i], Z['sF'][i], Z['sv'][i]; sc = np.abs(D[ch, w]).max()
    ax = f.add_subplot(gA[0, k])
    if k == 0: axA = ax
    ax.plot(t[w], D[ch, w]/sc, c=INK, lw=2.0, alpha=.35, label=r'joint-induced response $\mathbf{D}$')
    ax.plot(t[w], -sF[ch, w]/(m*sc), c=BLUE, lw=0.8, label=r'$-\mathbf{s}_F/m$ (slip load)')
    ax.plot(t[w], -sv[ch, w]/(a*sc), c=RED, lw=0.8, ls='--', label=r'$-\mathbf{s}_v/a$ (joint stiffness along $\mathbf{v}$)')
    cF = np.corrcoef(-sF.ravel(), D.ravel())[0, 1]; cv = np.corrcoef(-sv.ravel(), D.ravel())[0, 1]
    ax.set_title(r'(%s) $\rho=%g$: %s' % ('ab'[k], rho, 'three curves coincide (stick)' if rho < 1 else 'curves separate (slip)'))
    CT.append(r'(%s) corr$(-\mathbf{s}_F,\mathbf{D})=%.4f$, corr$(-\mathbf{s}_v,\mathbf{D})=%.4f$' % ('ab'[k], cF, cv))   # shown below the legend, outside the axes
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel('time [s]'); ax.set_ylabel('normalised,\ntop sensor of T5'); ax.grid(alpha=.3)
    if k == 0: ax.legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(1.2, -0.33), ncol=3, frameon=False,
                         handlelength=1.6, columnspacing=1.0, handletextpad=0.5)
axA.text(1.2, -0.56, CT[0] + '\n' + CT[1], transform=axA.transAxes, fontsize=8.5, ha='center', va='top')
ax = f.add_subplot(gT[1].subgridspec(1, 2, width_ratios=[3.0, 1.0], wspace=0.02)[0, 0])
cF = [np.corrcoef(-Z['sF'][i].ravel(), Z['D'][i].ravel())[0, 1] for i in range(len(RH))]
cv = [np.corrcoef(-Z['sv'][i].ravel(), Z['D'][i].ravel())[0, 1] for i in range(len(RH))]
nF = [np.linalg.norm(Z['sF'][i])/(m*np.linalg.norm(Z['D'][i])) for i in range(len(RH))]
nv = [np.linalg.norm(Z['sv'][i])/(a*np.linalg.norm(Z['D'][i])) for i in range(len(RH))]
ms = 4.5
ax.semilogx(RH, cF, 'o-', c=BLUE, ms=ms, label=r'corr$(-\mathbf{s}_F,\mathbf{D})$'); ax.semilogx(RH, cv, 's-', c=RED, ms=ms, label=r'corr$(-\mathbf{s}_v,\mathbf{D})$')
ax.semilogx(RH, nF, 'o:', c=BLUE, mfc='none', ms=ms, label=r'$\|\mathbf{s}_F\|/(m\|\mathbf{D}\|)$'); ax.semilogx(RH, nv, 's:', c=RED, mfc='none', ms=ms, label=r'$\|\mathbf{s}_v\|/(a\|\mathbf{D}\|)$')
ax.axhline(1, c='k', lw=0.8); ax.axvspan(0.08, 0.75, color='#eef2f7', zorder=0)
ax.text(0.12, 0.06, 'stick: $\\mathbf{s}_F$ and $\\mathbf{s}_v$ parallel to $\\mathbf{D}$;\nsize ratios $\\to1$ as $\\rho\\to0$\n(corrections $O(\\rho^m)$)', fontsize=8.5, color='0.3')
ax.set_ylim(0, 1.7); ax.set_xlim(0.08, 9); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_title('(c) Lemma 1 across activation levels (all T5 channels)')
ax.set_yticks(np.arange(0, 1.51, 0.25))
ax.legend(fontsize=8.5, loc='center left', bbox_to_anchor=(1.01, 0.5), ncol=1, handletextpad=0.5, frameon=False); ax.grid(alpha=.3, which='both')
LR = json.load(open('results_explain/linres_tower.json'))
for k, rho in enumerate((0.5, 0.75, 1.0, 1.5)):
    q = LR[str(rho)]; r = np.array(q['r']); dc = np.array(q['dclean']); tt = np.arange(r.size)/fs; ww = (tt > 1.6) & (tt < 4.6); s = q['sig']
    ax = f.add_subplot(gD[k//2, k % 2]); ax.fill_between(tt[ww], -2*s, 2*s, color='0.88', label=r'$\pm2\sigma$ noise band')
    ax.plot(tt[ww], r[ww], c='0.55', lw=0.4, label='residual (noisy data)'); ax.plot(tt[ww], dc[ww], c=RED, lw=0.9, label='unexplained by any linear model')
    ax.set_title(r'(%s) $\rho=%g$: $c_{\mathrm{lin}}=%.2f$' % ('defg'[k], rho, q['c'])); ax.set_xlabel('time [s]'); ax.grid(alpha=.3)
    lim = max(4*s, 1.15*np.abs(dc[ww]).max()); ax.set_ylim(-lim, lim)
    ax.set_yticks([np.arange(-0.03, 0.031, 0.01), np.arange(-0.04, 0.041, 0.02), [-0.1, -0.05, 0, 0.05, 0.1], np.arange(-1, 1.01, 0.5)][k])   # tick steps of the original figure
    if k == 0:
        ax.set_ylabel('best-linear-fit\nresidual [m/s$^2$]'); hl = ax.get_legend_handles_labels()
    if k == 3:   # legend of panel (d), placed below panels (f)-(g) so it covers no data
        ax.legend(*hl, fontsize=8.5, loc='upper center', bbox_to_anchor=(-0.17, -0.47), ncol=3, frameon=False,
                  handlelength=1.6, columnspacing=1.0, handletextpad=0.5)
f.savefig(OUTD+'fig_mechanism.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_mechanism')
