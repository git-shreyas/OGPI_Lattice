"""Figure 1 of the paper (fig1_model.pdf): the 12-DOF braced lattice and the series bar-joint element.
Plot code from paper_figs.py (Fig. 1 block) at journal size. Inputs: none read from disk; the lattice geometry comes
from og_core.build_model(). Output: paper_figures/out/fig1_model.pdf.
Run from python_twin/:  python paper_figures/fig01_fig1_model.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib.patches import Rectangle
import og_core as oc
_mt.SHRINK_FACTOR = 0.8          # larger mathtext sub/superscripts (default 0.7)
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
FS = 9.0                         # base text size (pt)
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
def save(f, name): f.savefig(OUT+name+'.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)

m = oc.build_model(); X = m['X']
f, ax = plt.subplots(1, 2, figsize=(8.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1.55], wspace=0.05))
for e, (i, j) in enumerate(m['conn']):
    jt = m['isj'][e] == 1
    ax[0].plot(X[[i, j], 0], X[[i, j], 1], '-', c='C3' if jt else 'k', lw=1.4 if jt else 2.4, zorder=1)
    if jt:
        mid = 0.82*X[i]+0.18*X[j]; ax[0].plot(*mid, 's', ms=5, mfc='w', mec='C3', zorder=3)
ax[0].plot(X[:, 0], X[:, 1], 'o', c='k', ms=5, zorder=2)
ax[0].plot([-0.4, 2.4], [0, 0], 'k', lw=1); [ax[0].plot([x-0.1, x+0.1], [-0.08, -0.08], 'k', lw=0.8) for x in (0, 2)]
dof_node = {d: (n, c) for n in range(8) for c in range(2) for d in [m['dofmap'][n, c]] if d >= 0}
for k, d in enumerate([0, 4, 8, 10, 6]):
    n, c = dof_node[d]; ax[0].annotate('', xy=(X[n, 0]+(0.32 if X[n, 0] > 1 else -0.32), X[n, 1]), xytext=(X[n, 0], X[n, 1]),
                                       arrowprops=dict(arrowstyle='->', color='C0', lw=1.2))
ax[0].annotate('', xy=(2.3, -0.25), xytext=(-0.3, -0.25), arrowprops=dict(arrowstyle='<->', color='0.4'))
ax[0].text(1.0, -0.55, r'ground motion $a_g(t)$', ha='center', color='0.3')
ax[0].plot([], [], 'k', lw=2.4, label='chord (elastic)'); ax[0].plot([], [], 'C3', lw=1.4, label='brace with slip joint (square)')
ax[0].plot([], [], 'C0', marker=r'$\rightarrow$', ls='', ms=9, label='accelerometer (5)')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False); ax[0].set_aspect('equal'); ax[0].axis('off')
ax[0].set_title('(a) 12-DOF braced lattice, 3 levels')
a = ax[1]; a.axis('off'); a.set_xlim(0, 10); a.set_ylim(0, 6)
a.plot([0.3, 1.2], [3, 3], 'k', lw=1.5); zz = np.linspace(1.2, 3.6, 13); a.plot(zz, 3+0.35*np.array([0, 1, -1]*4+[0]), 'k', lw=1.2)
a.text(2.4, 3.65, r'bar $k_b$', ha='center')
a.plot([3.6, 4.2], [3, 3], 'k', lw=1.5); a.add_patch(Rectangle((4.2, 2.2), 3.2, 1.6, fc='#fdecea', ec='C3', lw=1.4))
a.text(5.8, 3.3, 'joint law', ha='center', color='C3', fontsize=FS); a.text(5.8, 2.6, r'$N=\alpha k_j\delta_j$'+'\n'+r'$+(1-\alpha)F_y z$', ha='center', va='center', fontsize=8.5)
a.plot([7.4, 8.3], [3, 3], 'k', lw=1.5); a.annotate('', xy=(9.4, 3), xytext=(8.3, 3), arrowprops=dict(arrowstyle='->', lw=1.2)); a.text(9.5, 3, r'$N$', va='center')
a.annotate('', xy=(7.4, 1.7), xytext=(4.2, 1.7), arrowprops=dict(arrowstyle='<->', color='0.4')); a.text(5.8, 1.3, r'$\delta_j$ (internal state)', ha='center', color='0.3')
a.annotate('', xy=(7.4, 0.8), xytext=(1.2, 0.8), arrowprops=dict(arrowstyle='<->', color='0.4')); a.text(4.3, 0.4, r'bar elongation $\delta_e(\mathbf{u})$', ha='center', color='0.3')
a.text(0.2, 5.4, r'$\dot z=\dfrac{\dot\delta_j}{\delta_y}\,h(z,\mathrm{sgn}\,\dot\delta_j),\quad \delta_y=F_y/k_j$', fontsize=FS)
a.text(0.2, 4.6, r'Bouc–Wen ($m=n$), Dahl ($m=1$), or neural closure $h_w$', fontsize=8.5, color='C3')
a.set_title(r'(b) series bar–joint operator, $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\top}\mathbf{N}$')
save(f, 'fig1_model')
print('saved fig1_model')
