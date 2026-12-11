"""Figure 15 of the paper (fig_tower3d_results.pdf): studies on the 3D tower. (a) which faces slip against the excitation
angle, (b) scaling law in 3D, (c) slip load of each face. Plot code from the second block of fig3d.py at journal size
((a) full width on top, (b) and (c) below, 6.5 in wide); load only, no model build and no simulation.
Input: results_3d/studies_python.json. Output: paper_figures/out/fig_tower3d_results.pdf.
Run from python_twin/:  python paper_figures/fig15_fig_tower3d_results.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
FS = 8.5
plt.rcParams.update({'font.size': FS, 'axes.titlesize': 9.0, 'legend.fontsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'axes.labelsize': FS, 'savefig.dpi': 300, 'axes.linewidth': 0.8, 'legend.borderaxespad': 0.3,
                     'legend.handlelength': 1.6, 'legend.columnspacing': 1.0, 'legend.labelspacing': 0.3})
R = json.load(open('results_3d/studies_python.json'))
INK, RED, BLUE, GRN, ORG = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22'; FC = ['#1f5fa8', '#c0392b', '#2e7d32', '#e67e22']
FN = ['face y$-$', 'face x$+$', 'face y$+$', 'face x$-$']
FWI, WR, WS = 7.05, [3.0, 3.5], 0.30          # figure width [in], width ratios and spacing of the bottom row
f = plt.figure(figsize=(FWI, 5.3)); gs = f.add_gridspec(2, 2, hspace=0.5, wspace=WS, height_ratios=[2.05, 1.55], width_ratios=WR)
S1 = np.array(R['S1']); ax = f.add_subplot(gs[0, :])
ax.plot(S1[:, 0], S1[:, 2], 'o-', c=FC[0], ms=5, label=r'faces y$\pm$ (parallel to x)'); ax.plot(S1[:, 0], S1[:, 3], 's-', c=FC[1], ms=5, label=r'faces x$\pm$ (parallel to y)')
ax.set_xlabel(r'excitation angle $\varphi$ from the transverse axis [deg]'); ax.set_ylabel(r'braces with peak $\geq0.8F_y$ (of 24 per face)'); ax.set_xticks([0, 22.5, 45, 67.5, 90]); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax.set_title(r'(a) Which faces slip depends on the excitation direction ($\rho=2$)'); ax.legend(ncol=2); ax.grid(alpha=.3)
S2 = np.array(R['S2']); ax = f.add_subplot(gs[1, 0])
ax.loglog(S2[:, 0], S2[:, 1], 'o-', c=INK, label='all 5 parameters unknown'); ax.loglog(S2[:, 0], S2[:, 2], 's-', c=BLUE, label=r'$\kappa$ known')
ax.loglog(S2[:, 0], S2[:, 3], '^:', c='0.5', label='all others known (slope %.2f on [0.2, 0.5])' % np.polyfit(np.log(S2[:3, 0]), np.log(S2[:3, 3]), 1)[0])
ax.axhspan(0.01, 0.1, color='k', alpha=.06); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel(r'Cramér–Rao sd$(\ln F_y)$'); ax.set_xticks([0.2, 0.35, 0.5, 1, 2]); ax.set_xticklabels(['0.2', '0.35', '0.5', '1', '2']); ax.minorticks_off(); ax.set_title(r'(b) Scaling law in 3D ($\varphi=0$, 8 channels)'); ax.legend(fontsize=FS, loc='upper left', bbox_to_anchor=(-0.32, -0.33), frameon=False); ax.grid(alpha=.3, which='both')
S3 = np.array(R['S3']); ax = f.add_subplot(gs[1, 1]); w = 0.2; lab = [r'$\varphi=0^\circ$', r'$\varphi=45^\circ$', r'$\varphi=90^\circ$', 'two\nrecords\n(0° + 90°)']
for k in range(4): ax.bar(np.arange(4)+(k-1.5)*w, S3[:, 1+k], width=w, color=FC[k], label=FN[k])
ax.set_yscale('log'); ax.axhline(0.1, c='k', ls='--', lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=FS); ax.set_ylabel(r'CRLB sd$(\ln F_{y,\mathrm{face}})$')
ax.set_title(r'(c) Slip load of each face ($\rho=1.5$; $s_c,s_b,\xi$ free)'); ax.legend(ncol=2, fontsize=FS, loc='upper right', bbox_to_anchor=(1.0, -0.42), frameon=False); ax.grid(alpha=.3, axis='y', which='both'); ax.set_axisbelow(True)
f.savefig(OUT+'fig_tower3d_results.pdf', bbox_inches='tight'); print('saved fig_tower3d_results')
