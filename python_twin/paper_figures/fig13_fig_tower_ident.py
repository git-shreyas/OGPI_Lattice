"""Figure 13 of the paper (fig_tower_ident.pdf): identifiability on the planar tower. (a) scaling rho^-m of sd(ln F_y) with
the 12-DOF lattice curves for comparison, (b) progressive activation of the 24 joints, (c) conditioning, (d) MAC of the
joint-induced response. Plot code from the Fig. T2 block of tower_figs.py at journal size; load only.
Inputs: results_tower/tower_ident.json, e1_F.npy, o2_dahl.json; M['isj'] from og_exp_tower (model build only).
Output: paper_figures/out/fig_tower_ident.pdf.
Run from python_twin/:  python paper_figures/fig13_fig_tower_ident.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import og_exp_tower as ex
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
M = ex.M; J = json.load(open('results_tower/tower_ident.json')); RH = np.array(J['rhos'])
BLUE = '#1f5fa8'
F1 = np.load('e1_F.npy'); D12 = json.load(open('o2_dahl.json')); LAY = [0, 4, 8, 10, 6]
lat = {'BW n=2': [1/np.sqrt(F1[0, b][LAY].sum(0)[3, 3]) for b in range(10)], 'BW n=4': [1/np.sqrt(F1[1, b][LAY].sum(0)[3, 3]) for b in range(10)], 'Dahl i=1': D12['-1.0']['sdc']}
COL = {'BW n=2': BLUE, 'BW n=4': '#7b2cbf', 'Dahl i=1': '#e67e22'}; LBL = {'BW n=2': r'Bouc–Wen $m=2$', 'BW n=4': r'Bouc–Wen $m=4$', 'Dahl i=1': r'Dahl $m=1$'}
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'legend.fontsize': 8.5, 'savefig.dpi': 300, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'grid.linewidth': 0.6, 'pdf.fonttype': 42})
f = plt.figure(figsize=(6.5, 5.5)); LK = dict(loc='upper center', bbox_to_anchor=(0.5, -0.27), labelspacing=0.3, borderpad=0.35, handlelength=2.4)
# top row: (a) full width; bottom row: (b), (c), (d) with the (b), (c) legends under their axes
f.subplots_adjust(left=0, right=1, bottom=0, top=1)
def A(x0, y0, w, h): return f.add_axes([x0/468, y0/396, w/468, h/396])
ax = [A(48, 262, 416, 104), A(44, 72, 98, 140), A(190, 72, 98, 140), A(329, 92, 100, 100)]
LF0, TF3, MACF = 8.5, FS, 8.5
for lab in ('BW n=4', 'BW n=2', 'Dahl i=1'):
    ax[0].loglog(RH, J[lab]['sdc'], 'o-', c=COL[lab], ms=3.5, lw=1.7, label='tower, %s: slope %.2f' % (LBL[lab], J[lab]['slope']))
    ax[0].loglog(RH, lat[lab], '--', c=COL[lab], lw=1.0, alpha=.7)
ax[0].plot([], [], 'k--', lw=1, label='12-DOF lattice'); ax[0].axvspan(0.1, 0.75, color='0.93', zorder=0)
ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel(r'sd$(\ln F_y\,|\,$others$)$, layout T5'); ax[0].set_title(r'(a) Scaling $\rho^{-m}$ on the tower'); ax[0].legend(fontsize=LF0); ax[0].grid(alpha=.3, which='both')
for lab, mk, ms, ls in (('BW n=4', 's', 7, '-'), ('BW n=2', 'o', 5, '--'), ('Dahl i=1', '^', 3.5, ':')):
    a = np.array(J[lab]['npk'])[:, M['isj'] == 1]; ax[1].semilogx(RH, (a >= 0.8).mean(1)*24, marker=mk, ls=ls, c=COL[lab], ms=ms, mfc='none' if mk != '^' else COL[lab], label=LBL[lab])
ax[1].set_xlabel(r'activation ratio $\rho$'); ax[1].set_ylabel(r'braces with peak force $\geq0.8F_y$'); ax[1].set_ylim(0, 24.5); ax[1].set_title('(b) Progressive activation of the 24 joints'); ax[1].legend(**LK); ax[1].grid(alpha=.3, which='both')
for lab in ('BW n=4', 'BW n=2', 'Dahl i=1'):
    ax[2].loglog(RH, J[lab]['cond'], 'o-', c=COL[lab], ms=3.5, label=LBL[lab])
ax[2].set_xlabel(r'activation ratio $\rho$'); ax[2].set_ylabel('condition number of F (T5)'); ax[2].set_title('(c) Conditioning'); ax[2].legend(**LK); ax[2].grid(alpha=.3, which='both')
ax[3].set_anchor('S'); ax[3].yaxis.labelpad = 1; ax[3].set_position([329/468, 92/396, 100/468, 100/396])
im = ax[3].imshow(np.array(J['BW n=2']['MAC']), cmap='viridis', vmin=0, vmax=1); ax[3].set_xticks(range(10)); ax[3].set_yticks(range(10))
ax[3].set_xticklabels([('%g' % r) for r in RH], rotation=90, fontsize=MACF); ax[3].set_yticklabels([('%g' % r) for r in RH], fontsize=MACF)
ax[3].set_xlabel(r'$\rho$'); ax[3].set_ylabel(r'$\rho$'); ax[3].set_title('(d) MAC of joint-induced response\n(Bouc–Wen $m=2$)', fontsize=TF3); f.colorbar(im, cax=A(435, 92, 6, 100), ticks=np.linspace(0, 1, 6))
f.savefig(OUT+'fig_tower_ident.pdf', bbox_inches='tight', pad_inches=0.05)
print('saved fig_tower_ident')
