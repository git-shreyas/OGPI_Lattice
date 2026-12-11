"""Figure for the 3D transmission-tower study (results identical in MATLAB and Python; numbers from run3d_studies)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from og3d import build_tower3d, simulate3d, tangent0, THETA_NOM
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.3, 'legend.fontsize': 7.0, 'savefig.dpi': 300})
M = build_tower3d(); X = M['X']; R = json.load(open('results_3d/studies_python.json'))
INK, RED, BLUE, GRN, ORG = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22'; FC = ['#1f5fa8', '#c0392b', '#2e7d32', '#e67e22']
FN = ['face y$-$', 'face x$+$', 'face y$+$', 'face x$-$']
def draw(ax, vals=None, disp=None, cmap=plt.cm.inferno_r):
    P = X.copy()
    if disp is not None:
        for n in range(4, X.shape[0]): P[n] += disp[M['dofmap'][n]]
    segs = np.array([P[[i, j]] for i, j in M['conn']]); isj = M['isj'] == 1
    ax.add_collection3d(Line3DCollection(segs[~isj], colors=INK, linewidths=1.3))
    if vals is None: ax.add_collection3d(Line3DCollection(segs[isj], colors=[FC[f] for f in M['face'][isj]], linewidths=0.8))
    else:
        lc = Line3DCollection(segs[isj], cmap=cmap, linewidths=1.6); lc.set_array(np.clip(vals[isj], 0, 1)); lc.set_clim(0, 1); ax.add_collection3d(lc)
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_zlim(0, 31); ax.set_box_aspect((1, 1, 3.0)); ax.view_init(elev=14, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0, 10, 20, 30]); ax.tick_params(labelsize=6); ax.set_zlabel('z [m]', fontsize=7, labelpad=-2)
f = plt.figure(figsize=(15.5, 4.9)); gs = f.add_gridspec(1, 6, wspace=0.05)
ax = f.add_subplot(gs[0], projection='3d'); draw(ax)
for k in range(4): ax.plot([], [], c=FC[k], label=FN[k])
ax.quiver(-4.5, -4.5, 0, 3, 0, 0, color='k', arrow_length_ratio=0.25); ax.text(-1.3, -4.5, 0.4, 'x', fontsize=8); ax.quiver(-4.5, -4.5, 0, 0, 3, 0, color='k', arrow_length_ratio=0.25); ax.text(-4.5, -1.3, 0.4, 'y', fontsize=8)
ax.legend(loc='upper left', fontsize=6, bbox_to_anchor=(-0.15, 1.02)); ax.set_title('(a) 3D tower: 108 DOF,\n96 bolted face braces', fontsize=8.8)
K = tangent0(M, THETA_NOM); Mi = 1/np.sqrt(M['M']); w2, V = np.linalg.eigh(0.5*((Mi[:, None]*K)*Mi[None, :]+((Mi[:, None]*K)*Mi[None, :]).T)); Phi = Mi[:, None]*V
for q, (k, nm) in enumerate(((0, 'transverse sway'), (1, 'torsion'), (2, 'longitudinal sway'))):
    ax = f.add_subplot(gs[1+q], projection='3d'); ph = Phi[:, k]/np.abs(Phi[:, k]).max()*4.0
    draw(ax, disp=ph); ax.set_title('(%s) %s\n%.2f Hz' % ('bcd'[q], nm, np.sqrt(w2[k])/2/np.pi), fontsize=8.8)
for q, phi in enumerate((0.0, 45.0)):
    A = R['S1'][[r[0] for r in R['S1']].index(phi)][1]; simulate3d(M, THETA_NOM, 1e-3, 6.0, A, [0], phi=phi*np.pi/180)
    ax = f.add_subplot(gs[4+q], projection='3d'); draw(ax, vals=simulate3d.last['Npk']/np.exp(THETA_NOM[3]))
    ax.set_title(r'(%s) peak $N_e/F_y$, $\rho=2$,' '\n' r'excitation at $\varphi=%g^\circ$' % ('ef'[q], phi), fontsize=8.8)
    ax.quiver(0, 0, 0.5, 4*np.cos(phi*np.pi/180), 4*np.sin(phi*np.pi/180), 0, color=RED, arrow_length_ratio=0.25, lw=1.5)
    if q == 1:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.inferno_r, norm=plt.Normalize(0, 1)); cb = f.colorbar(sm, cax=f.add_axes([0.915, 0.25, 0.006, 0.45])); cb.set_label(r'peak $N_e/F_y$', fontsize=7); cb.ax.tick_params(labelsize=6)
f.savefig(OUT+'fig_tower3d_model.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_tower3d_model.png', bbox_inches='tight')
f = plt.figure(figsize=(15.5, 4.3)); gs = f.add_gridspec(1, 6, wspace=0.75)
S1 = np.array(R['S1']); ax = f.add_subplot(gs[0, 0:2])
ax.plot(S1[:, 0], S1[:, 2], 'o-', c=FC[0], ms=5, label=r'faces y$\pm$ (parallel to x)'); ax.plot(S1[:, 0], S1[:, 3], 's-', c=FC[1], ms=5, label=r'faces x$\pm$ (parallel to y)')
ax.set_xlabel(r'excitation angle $\varphi$ from the transverse axis [deg]'); ax.set_ylabel(r'braces with peak $\geq0.8F_y$ (of 24 per face)'); ax.set_xticks([0, 22.5, 45, 67.5, 90])
ax.set_title(r'(a) Which faces slip depends on the excitation direction ($\rho=2$)'); ax.legend(ncol=2); ax.grid(alpha=.3)
S2 = np.array(R['S2']); ax = f.add_subplot(gs[0, 2:4])
ax.loglog(S2[:, 0], S2[:, 1], 'o-', c=INK, label='all 5 parameters unknown'); ax.loglog(S2[:, 0], S2[:, 2], 's-', c=BLUE, label=r'$\kappa$ known')
ax.loglog(S2[:, 0], S2[:, 3], '^:', c='0.5', label='all others known (slope %.2f on [0.2, 0.5])' % np.polyfit(np.log(S2[:3, 0]), np.log(S2[:3, 3]), 1)[0])
ax.axhspan(0.01, 0.1, color='k', alpha=.06); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel(r'Cramér–Rao sd$(\ln F_y)$'); ax.set_xticks([0.2, 0.35, 0.5, 1, 2]); ax.set_xticklabels(['0.2', '0.35', '0.5', '1', '2']); ax.minorticks_off(); ax.set_title(r'(b) Scaling law in 3D ($\varphi=0$, 8 channels)'); ax.legend(fontsize=6.6); ax.grid(alpha=.3, which='both')
S3 = np.array(R['S3']); ax = f.add_subplot(gs[0, 4:6]); w = 0.2; lab = [r'$\varphi=0^\circ$', r'$\varphi=45^\circ$', r'$\varphi=90^\circ$', 'two records\n(0° + 90°)']
for k in range(4): ax.bar(np.arange(4)+(k-1.5)*w, S3[:, 1+k], width=w, color=FC[k], label=FN[k])
ax.set_yscale('log'); ax.axhline(0.1, c='k', ls='--', lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylabel(r'CRLB sd$(\ln F_{y,\mathrm{face}})$')
ax.set_title(r'(c) Slip load of each face ($\rho=1.5$; $s_c,s_b,\xi$ free)'); ax.legend(ncol=2, fontsize=6.5); ax.grid(alpha=.3, axis='y', which='both')
f.savefig(OUT+'fig_tower3d_results.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_tower3d_results.png', bbox_inches='tight'); print('saved')
