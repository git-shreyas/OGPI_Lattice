"""Figure 3 of the paper (fig_tower3d_model.pdf): the 3D lattice tower (108 DOF, 96 bolted face braces), its first three
modes and the peak brace forces at rho = 2 for excitation at 0 and 45 degrees. Plot code from fig3d.py at journal size.

By default the plotted arrays are read from paper_figures/data/cache_tower3d.npz and paper_figures/data/theta3.npy:
model geometry (M_X, M_conn, M_isj, M_face, M_dofmap), the eigen-analysis of the initial tangent at the nominal parameters
(w2, Phi), and the peak brace forces of two short deterministic simulations (6 s, dt = 1e-3 s) at the amplitudes stored
in results_3d/studies_python.json (Npk0 at 0 degrees, Npk45 at 45 degrees). theta3.npy is og3d.THETA_NOM.

With --simulate the arrays are recomputed with og3d (build_tower3d, tangent0, simulate3d); the figure is then identical
to the one drawn from the cache. Add --save-cache to overwrite the two cache files with the recomputed arrays.

Output: paper_figures/out/fig_tower3d_model.pdf.
Run from python_twin/:  python paper_figures/fig03_fig_tower3d_model.py [--simulate [--save-cache]]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
CACHE, THETA = 'paper_figures/data/cache_tower3d.npz', 'paper_figures/data/theta3.npy'


def simulate_arrays():
    """Recompute the cached arrays with the same calls as fig3d.py."""
    from og3d import build_tower3d, simulate3d, tangent0, THETA_NOM
    M = build_tower3d(); R = json.load(open('results_3d/studies_python.json'))
    K = tangent0(M, THETA_NOM); Mi = 1/np.sqrt(M['M']); w2, V = np.linalg.eigh(0.5*((Mi[:, None]*K)*Mi[None, :]+((Mi[:, None]*K)*Mi[None, :]).T)); Phi = Mi[:, None]*V
    npk = []
    for phi in (0.0, 45.0):
        A = R['S1'][[r[0] for r in R['S1']].index(phi)][1]; simulate3d(M, THETA_NOM, 1e-3, 6.0, A, [0], phi=phi*np.pi/180)
        npk.append(np.array(simulate3d.last['Npk'], copy=True))
    C = dict(Npk0=npk[0], Npk45=npk[1], phis=np.array([0.0, 45.0])*np.pi/180, Phi=Phi, w2=w2,
             **{'M_'+k: np.asarray(M[k]) for k in ('X', 'conn', 'isj', 'face', 'dofmap')})
    return C, np.asarray(THETA_NOM)


if '--simulate' in sys.argv:
    C, TH = simulate_arrays()
    if '--save-cache' in sys.argv: np.savez(CACHE, **C); np.save(THETA, TH)
else:
    C = np.load(CACHE); TH = np.load(THETA)
X = C['M_X']; CONN = C['M_conn']; ISJ = C['M_isj']; FACE = C['M_face']; DOFMAP = C['M_dofmap']
INK, RED = '#1d2733', '#c0392b'; FC = ['#1f5fa8', '#c0392b', '#2e7d32', '#e67e22']
FN = ['face y$-$', 'face x$+$', 'face y$+$', 'face x$-$']
_mt.SHRINK_FACTOR = 0.8
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8.5, 'savefig.dpi': 300})
TK, ZL, TT, XY, LG, CB = 8.5, 8.5, 9.0, 8.5, 8.5, 8.5
ZOOM, ZLP = 1.0, -4
def draw(ax, vals=None, disp=None, cmap=plt.cm.inferno_r):
    P = X.copy()
    if disp is not None:
        for n in range(4, X.shape[0]): P[n] += disp[DOFMAP[n]]
    segs = np.array([P[[i, j]] for i, j in CONN]); isj = ISJ == 1
    ax.add_collection3d(Line3DCollection(segs[~isj], colors=INK, linewidths=1.3))
    if vals is None: ax.add_collection3d(Line3DCollection(segs[isj], colors=[FC[f] for f in FACE[isj]], linewidths=0.8))
    else:
        lc = Line3DCollection(segs[isj], cmap=cmap, linewidths=1.6); lc.set_array(np.clip(vals[isj], 0, 1)); lc.set_clim(0, 1); ax.add_collection3d(lc)
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_zlim(0, 31)
    ax.set_box_aspect((1, 1, 3.0), zoom=ZOOM); ax.view_init(elev=14, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0, 10, 20, 30]); ax.tick_params(labelsize=TK)
    ax.set_zlabel('z [m]', fontsize=ZL, labelpad=ZLP)
SQ = 2.45                                    # side of each (square) 3D axes [in]
CX = [1.45, 3.2, 4.95]; GAP = 0.47           # square centres [in]; title band [in]
W = 6.5; H = 2*SQ+2*GAP
f = plt.figure(figsize=(W, H)); yb = [SQ+GAP, 0.0]
AX = []
for r in range(2):
    for c in range(3):
        a = f.add_axes([(CX[c]-SQ/2)/W, yb[r]/H, SQ/W, SQ/H], projection='3d'); a.set_facecolor('none'); AX.append(a)
def nxt(i): return AX[i]
ax = nxt(0); draw(ax)
for k in range(4): ax.plot([], [], c=FC[k], label=FN[k])
ax.quiver(-4.5, -4.5, 0, 3, 0, 0, color='k', arrow_length_ratio=0.25); ax.text(-1.6, -4.5, -0.45, 'x', fontsize=XY, ha='center', va='top'); ax.quiver(-4.5, -4.5, 0, 0, 3, 0, color='k', arrow_length_ratio=0.25); ax.text(-4.5, -1.6, 0.4, 'y', fontsize=XY, ha='right', va='bottom')
ax.legend(loc='upper left', fontsize=LG, bbox_to_anchor=(-0.01, (yb[0]+0.93*SQ)/H), bbox_transform=f.transFigure, handlelength=1.4, borderpad=0.3)
ax.set_title('(a) 3D tower: 108 DOF,\n96 bolted face braces', fontsize=TT)
w2 = C['w2']; Phi = C['Phi']
for q, (k, nm) in enumerate(((0, 'transverse sway'), (1, 'torsion'), (2, 'longitudinal sway'))):
    ax = nxt(1+q); ph = Phi[:, k]/np.abs(Phi[:, k]).max()*4.0
    draw(ax, disp=ph); ax.set_title('(%s) %s\n%.2f Hz' % ('bcd'[q], nm, np.sqrt(w2[k])/2/np.pi), fontsize=TT)
for q, (phi, npk) in enumerate(((0.0, C['Npk0']), (45.0, C['Npk45']))):
    ax = nxt(4+q); draw(ax, vals=npk/np.exp(float(TH[3])))
    ax.set_title(r'(%s) peak $N_e/F_y$, $\rho=2$,' '\n' r'excitation at $\varphi=%g^\circ$' % ('ef'[q], phi), fontsize=TT)
    ax.quiver(0, 0, 0.5, 4*np.cos(phi*np.pi/180), 4*np.sin(phi*np.pi/180), 0, color=RED, arrow_length_ratio=0.25, lw=1.5)
    if q == 1:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.inferno_r, norm=plt.Normalize(0, 1))
        cax = f.add_axes([5.98/W, 0.18*SQ/H, 0.08/W, 0.62*SQ/H])
        cb = f.colorbar(sm, cax=cax); cb.set_label(r'peak $N_e/F_y$', fontsize=CB); cb.ax.tick_params(labelsize=TK)
f.savefig(OUT+'fig_tower3d_model.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_tower3d_model')
