"""Figure 2 of the paper (fig_tower_model.pdf): 30 m planar tower model, sway modes and peak brace forces, with an inset
that shows how a bolted brace-to-leg connection is represented (a brace bar in series with a joint element of stiffness
k_j, slip load F_y and rate law h; schematic, not to scale). Plot code from fig_tower_model.py at journal size.
Inputs: results_tower/tower_ident.json, results_tower/tower_sensors.json; the tower model is built by og_exp_tower
(model build and static tangent eigen-analysis only, no time integration). Output: paper_figures/out/fig_tower_model.pdf.
Run from python_twin/:  python paper_figures/fig02_fig_tower_model.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch, ConnectionPatch
import og_exp_tower as ex
from og_nn import *
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
FS = 8.6
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'legend.fontsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); plt.close(f)
M = ex.M; X = M['X']; J = json.load(open('results_tower/tower_ident.json')); RH = np.array(J['rhos'])
SENS = json.load(open('results_tower/tower_sensors.json'))
GREEDY = [s for s in SENS if s['rho'] == 2.0 and s['k'] == 5][0]['greedy']
INK, RED, BLUE, GRN = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32'
def node_of(d):
    n, c = np.argwhere(M['dofmap'] == d)[0]; return n, c
def draw_tower(ax, vals=None, cmap=None, norm=None, lw_el=2.6):
    segs = [X[[i, j]] for i, j in M['conn']]; isj = M['isj'] == 1
    ax.add_collection(LineCollection([s for s, k in zip(segs, isj) if not k], colors=INK, linewidths=lw_el, zorder=2))
    if vals is None:
        ax.add_collection(LineCollection([s for s, k in zip(segs, isj) if k], colors=RED, linewidths=1.3, zorder=1))
    else:
        lc = LineCollection([s for s, k in zip(segs, isj) if k], cmap=cmap, norm=norm, linewidths=2.2, zorder=1)
        lc.set_array(np.asarray(vals)[isj]); ax.add_collection(lc); return lc
    ax.plot(X[:, 0], X[:, 1], 'o', c=INK, ms=2.5, zorder=3)
def frame(ax):
    ax.plot([-5.2, 5.2], [0, 0], c=INK, lw=1.0); ax.set_xlim(-5.6, 5.6); ax.set_ylim(-1.2, 31.5); ax.set_aspect('equal'); ax.axis('off')

# Journal-size layout (6.5 in wide, all text >= 8.6 pt). Same panels, curves, markers, colours and text as fig_tower_model.py.
W, H = 6.5, 7.37
TOPY, TOPH = 3.49, 3.45                     # (a), (b) axes
BPOS = (5.2, TOPY, 1.3, TOPH)               # (b)
BY, BH, CX0, CW, EX0, EW = 0.05, 2.75, 0.0, 1.25, 2.5, 1.0   # bottom row (c)-(g)
CBPOS = (5.62, 0.4, 0.09, 2.05)
def A(x, y, w, h): return [x/W, y/H, w/W, h/H]
f = plt.figure(figsize=(W, H))
ax = f.add_axes(A(2.3, TOPY, 2.8, TOPH)); draw_tower(ax); frame(ax)
circ = []
for i, j in M['conn'][M['isj'] == 1]:
    m = 0.85*X[i]+0.15*X[j]; circ.append(m); ax.plot(*m, 'o', ms=3.6, mfc='white', mec=RED, mew=1.0, zorder=4)
# load arrows: start/end offsets from the node in points (not data units), so the shaft and the gap to the node keep their
# printed size when the tower axes shrink; the arrow head is fixed in points anyway. Green arrows start outside the 8 pt square.
from matplotlib.transforms import offset_copy
def node_arrow(ax, p, dx, dy, d0, d1, col):
    ax.annotate('', xy=p, xycoords=offset_copy(ax.transData, fig=ax.figure, x=d1*dx, y=d1*dy, units='points'),
                xytext=p, textcoords=offset_copy(ax.transData, fig=ax.figure, x=d0*dx, y=d0*dy, units='points'),
                arrowprops=dict(arrowstyle='-|>', color=col, lw=1.4, shrinkA=0, shrinkB=0))
AB0, AB1, AG0, AG1 = 3.0, 11.5, 6.0, 14.5
for d in ex.LAY_T5:
    n, c = node_of(d); node_arrow(ax, X[n], 1, 0, AB0, AB1, BLUE)
for d in GREEDY:
    n, c = node_of(d); ax.plot(X[n, 0], X[n, 1], 's', ms=8, mfc='none', mec=GRN, mew=1.6, zorder=5)
    if c == 1: node_arrow(ax, X[n], 0, -1, AG0, AG1, GRN)
ax.annotate('', xy=(4.6, -0.7), xytext=(-4.6, -0.7), arrowprops=dict(arrowstyle='<|-|>', color='0.5', lw=1.2)); ax.text(0, -1.25, r'$a_g(t)$', ha='center', va='top', color='0.4')
ax.text(-4.5, 25.1, 'conductor', fontsize=FS, ha='center', color='0.35'); ax.text(-3.5, 31.0, 'earth wire', fontsize=FS, ha='center', color='0.35')
ax.set_title('(a) 30 m tower: 24 bolted braces (o),\nlayout T5 (blue), D-optimal layout (green)', fontsize=FS, pad=7)
circ = np.array(circ); cand = [k for k in range(len(circ)) if 9.0 < circ[k, 1] < 14.0 and circ[k, 0] < 0]
jk = cand[int(np.argmin(circ[cand, 0]))]; P = circ[jk]
ax.plot(*P, 'o', ms=9, mfc='none', mec='0.25', mew=1.1, zorder=6)

# ---------------- inset: how a bolted connection is modelled (same elements, re-spaced vertically) ----------------
IX, IY, IW, IH = 0.02, 3.17, 2.2, 4.15
YR = 10*IH/IW                                     # equal x/y scale inside the inset
ai = f.add_axes(A(IX, IY, IW, IH)); ai.set_xlim(0, 10); ai.set_ylim(0, YR); ai.axis('off')
ai.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, YR-0.4, boxstyle='round,pad=0.1,rounding_size=0.6', fc='#fafafa', ec='0.6', lw=0.8))
ai.text(5, YR-0.55, 'bolted joint (schematic)', ha='center', va='top', fontsize=9.0, weight='bold', color='0.2')
ai.text(5, YR-1.75, 'physical connection', ha='center', va='top', fontsize=FS, color='0.35')
# (i) physical connection, drawn in the original coordinates and mapped by T (uniform scale SD about the drawing centre)
SD, C0, C1 = 0.60, np.array([5.0, 16.3]), np.array([5.0, YR-5.45])
def T(p): return C1+SD*(np.asarray(p, float)-C0)
def rect(x, y, w, h, **kw): return Polygon([T((x, y)), T((x+w, y)), T((x+w, y+h)), T((x, y+h))], **kw)
ai.add_patch(rect(1.3, 12.6, 1.3, 8.2, fc=INK, ec=INK))                                          # leg
ai.add_patch(Polygon([T(q) for q in [[2.6, 13.6], [2.6, 19.6], [5.6, 18.0], [5.4, 14.4]]], fc='#c9ccd1', ec='0.35', lw=0.8))   # gusset plate
th = np.deg2rad(32); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-u[1], u[0]]); p0 = np.array([3.3, 15.6])
br = [p0-0.55*nrm, p0+6.4*u-0.55*nrm, p0+6.4*u+0.55*nrm, p0+0.55*nrm]
ai.add_patch(Polygon([T(q) for q in br], fc=RED, ec='#8e2a20', lw=0.8, alpha=0.9))                # brace angle
for s in (0.9, 2.3):
    c = T(p0+s*u); ai.add_patch(Circle(c, 0.34*SD, fc='white', ec=INK, lw=1.0)); ai.plot(*c, '.', c=INK, ms=2.5)
ai.text(*T((1.95, 12.3)), 'leg', ha='center', va='top', fontsize=FS, color='0.3')
ai.text(*T((8.6, 20.3)), 'brace', ha='center', va='bottom', fontsize=FS, color=RED)
ai.annotate('bolts', xy=T(p0+1.6*u-0.45*nrm), xytext=T((6.9, 13.0)), fontsize=FS, color='0.25', ha='center',
            arrowprops=dict(arrowstyle='-', color='0.45', lw=0.6))
# (ii) arrow
YA = T((0, 12.3))[1]-0.8
ai.annotate('', xy=(5, YA-1.3), xytext=(5, YA), arrowprops=dict(arrowstyle='-|>', color='0.35', lw=1.2))
ai.text(5.5, YA-0.65, 'lumped as', ha='left', va='center', fontsize=FS, color='0.35', style='italic')
# (iii) model: node - bar k_b - joint (spring + slider, hysteretic) - node, drawn horizontally
y = YA-3.0; xa, xb, xs0, xs1, xc, xd = 0.9, 3.4, 3.4, 5.4, 6.6, 9.1
ai.plot([xa, xb], [y, y], c=RED, lw=2.4, solid_capstyle='butt')                                  # bar
zz = np.linspace(xs0, xs1, 9); yy = y+np.r_[0, 0.45*(-1)**np.arange(1, 8), 0]
ai.plot(zz, yy, c=INK, lw=1.0)                                                                    # spring
ai.plot([xs1, xc-0.55], [y+0.2, y+0.2], c=INK, lw=1.0); ai.plot([xs1, xs1], [y, y+0.2], c=INK, lw=1.0)
ai.add_patch(Rectangle((xc-0.55, y-0.2), 1.1, 0.8, fc='white', ec=INK, lw=1.0))                  # slider block (series friction element)
ai.plot([xc-0.85, xc+1.3], [y-0.27, y-0.27], c=INK, lw=1.4)                                       # plate it slides on, tied to the right node
ai.plot([xc+1.3, xc+1.3, xd], [y-0.27, y, y], c=INK, lw=1.0)
for xn in (xa, xd): ai.plot(xn, y, 'o', ms=4.5, c=INK, zorder=5)
ai.text(xa, y+0.8, 'node', ha='center', va='bottom', fontsize=FS, color='0.35'); ai.text(xd, y+0.8, 'node', ha='center', va='bottom', fontsize=FS, color='0.35')
ai.text((xa+xb)/2, y-0.8, 'brace bar\n$k_b$ (elastic)', ha='center', va='top', fontsize=FS, color=RED)
ai.text((xs0+xc+0.6)/2, y+1.0, 'joint', ha='center', va='bottom', fontsize=FS, color=INK, weight='bold')
ai.text(6.75, y-0.8, '$k_j$, slip load $F_y$,\nrate law $h(z,s)$', ha='center', va='top', fontsize=FS, color=INK)
# (iv) force-slip loop of the joint (Bouc-Wen n=2 shape, schematic)
LB, LT = 1.0, y-2.4
al = f.add_axes(A(IX+1.05*IW/10, IY+LB*IH/YR, 8.45*IW/10, (LT-LB)*IH/YR))
xs = 3.0*np.sin(np.linspace(0, 4*np.pi, 4001)); zs = np.zeros_like(xs)
for k in range(1, len(xs)):
    dx = xs[k]-xs[k-1]; z0 = zs[k-1]; zs[k] = z0+dx*(1-z0*z0*(0.5*np.sign(dx*z0)+0.5))
h = len(xs)//2; al.plot(xs[h:], ALPHA*xs[h:]+(1-ALPHA)*zs[h:], c=RED, lw=1.1)
al.axhline(0, c='0.6', lw=0.6); al.axvline(0, c='0.6', lw=0.6); al.set_xticks([]); al.set_yticks([])
for sp in al.spines.values(): sp.set_color('0.6'); sp.set_linewidth(0.6)
al.set_xlabel(r'joint slip $\delta_j$', fontsize=FS, labelpad=1); al.set_ylabel('joint force', fontsize=FS, labelpad=1)
XL, YT = 1.2, 0.0                                 # extra room left of the loop for the text, and above it
yl = ALPHA*xs[h:]+(1-ALPHA)*zs[h:]; xm, ym = np.abs(xs).max(), np.abs(yl).max()
al.set_xlim(-xm*(1+0.06)-XL*xm, xm*1.06); al.set_ylim(-ym*1.08, ym*1.08+YT*ym)
tt = al.text(0.03, 0.96, 'slip above $F_y$:\nhysteresis', transform=al.transAxes, ha='left', va='top', fontsize=FS, color='0.3')
al.patch.set_alpha(0)
con = ConnectionPatch(xyA=P, coordsA=ax.transData, xyB=(9.7, T((0, 17.0))[1]), coordsB=ai.transData, color='0.45', lw=0.8, ls='--')
f.add_artist(con)

kb, kj, Fy, xi = params_from_theta(M, THETA_NOM)
K = init_tangent(X, M['conn'], M['dofmap'], M['L0'], kb, M['isj'], kj, Fy, ALPHA, np.array([2.0]), M['ndof'])
Mi = 1/np.sqrt(M['M']); w2, V = np.linalg.eigh(0.5*((Mi[:, None]*K)*Mi[None, :]+((Mi[:, None]*K)*Mi[None, :]).T)); Phi = Mi[:, None]*V
G = (Phi.T@(M['M']*M['r']))**2/np.einsum('ij,i,ij->j', Phi, M['M'], Phi)/(M['M']*M['r']).sum()
sway = [k for k in np.argsort(np.sqrt(w2)) if G[k] > 0.01][:3]
for q, k in enumerate(sway):
    ax = f.add_axes(A(*BPOS) if q == 0 else A(CX0+CW*(q-1), BY, CW, BH)); ph = Phi[:, k]/np.abs(Phi[:, k]).max()*1.1
    Xd = X.copy()
    for n in range(2, X.shape[0]): Xd[n] += ph[M['dofmap'][n]]
    ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.82', linewidths=1.0))
    ax.add_collection(LineCollection([Xd[[i, j]] for i, j in M['conn']], colors=BLUE, linewidths=1.2)); frame(ax)
    ax.set_title('(%s) sway mode %d\n%.2f Hz, %.0f%% mass' % ('bcd'[q], q+1, np.sqrt(w2[k])/2/np.pi, 100*G[k]), fontsize=FS)
npk = np.array(J['BW n=2']['npk']); norm = matplotlib.colors.Normalize(0, 1.0)
for q, rho in enumerate((0.5, 1.0, 2.0)):
    ax = f.add_axes(A(EX0+EW*q, BY, EW, BH)); lc = draw_tower(ax, npk[list(RH).index(rho)], plt.cm.inferno_r, norm, lw_el=1.8); frame(ax)
    ax.set_title('(%s) peak $N_e/F_y$\n$\\rho=%g$' % ('efg'[q], rho), fontsize=FS)
cax = f.add_axes(A(*CBPOS)); cb = f.colorbar(lc, cax=cax); cb.set_label(r'peak brace force / $F_y$', fontsize=FS); cb.ax.tick_params(labelsize=FS)
save(f, 'fig_tower_model'); print('saved fig_tower_model')
