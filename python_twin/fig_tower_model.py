"""Fig. 14 (tower model, modes, activation), standalone copy of the first block of tower_figs.py, with an inset added in the
round-4 revision (8 Dec 2026) that shows how a bolted connection is represented: a bolted brace-to-leg connection, lumped into
a brace bar in series with a joint element (stiffness k_j, slip load F_y, rate law h). The inset is a schematic, not to scale.
Two-row layout (inset, a, b / c-g) so that the figure prints at about 70% scale.
Reads results_tower/tower_ident.json and results_tower/tower_sensors.json.
Run from python_twin/:  python fig_tower_model.py"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch, ConnectionPatch
import og_exp_tower as ex
from og_nn import *
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.3, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f)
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

# two rows, laid out in inches: top = inset, (a), (b); bottom = (c)-(g) and the colour bar
W, H = 7.6, 9.6
def A(x, y, w, h): return [x/W, y/H, w/W, h/H]
f = plt.figure(figsize=(W, H))
ax = f.add_axes(A(2.45, 4.75, 3.0, 4.25)); draw_tower(ax); frame(ax)
circ = []
for i, j in M['conn'][M['isj'] == 1]:
    m = 0.85*X[i]+0.15*X[j]; circ.append(m); ax.plot(*m, 'o', ms=3.6, mfc='white', mec=RED, mew=1.0, zorder=4)
for d in ex.LAY_T5:
    n, c = node_of(d); ax.annotate('', xy=(X[n, 0]+1.3, X[n, 1]), xytext=(X[n, 0]+0.15, X[n, 1]), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.4))
for d in GREEDY:
    n, c = node_of(d); ax.plot(X[n, 0], X[n, 1], 's', ms=8, mfc='none', mec=GRN, mew=1.6, zorder=5)
    if c == 1: ax.annotate('', xy=(X[n, 0], X[n, 1]-1.4), xytext=(X[n, 0], X[n, 1]-0.15), arrowprops=dict(arrowstyle='-|>', color=GRN, lw=1.4))
ax.annotate('', xy=(4.6, -0.7), xytext=(-4.6, -0.7), arrowprops=dict(arrowstyle='<|-|>', color='0.5', lw=1.2)); ax.text(0, -1.25, r'$a_g(t)$', ha='center', va='top', color='0.4')
ax.text(-4.5, 25.1, 'conductor', fontsize=7, ha='center', color='0.35'); ax.text(-3.5, 31.0, 'earth wire', fontsize=7, ha='center', color='0.35')
ax.set_title('(a) 30 m tower: 24 bolted braces (o),\nlayout T5 (blue), D-optimal layout (green)', fontsize=8.8)
# highlighted joint: a left-side brace end at mid-height
circ = np.array(circ); cand = [k for k in range(len(circ)) if 9.0 < circ[k, 1] < 14.0 and circ[k, 0] < 0]
jk = cand[int(np.argmin(circ[cand, 0]))]; P = circ[jk]
ax.plot(*P, 'o', ms=9, mfc='none', mec='0.25', mew=1.1, zorder=6)

# ---------------- inset: how a bolted connection is modelled ----------------
IX, IY, IW, IH = 0.05, 4.6, 2.2, 4.85
ai = f.add_axes(A(IX, IY, IW, IH)); ai.set_xlim(0, 10); ai.set_ylim(0, 24); ai.axis('off')
ai.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 23.4, boxstyle='round,pad=0.1,rounding_size=0.6', fc='#fafafa', ec='0.6', lw=0.8))
ai.text(5, 23.0, 'bolted joint (schematic)', ha='center', va='top', fontsize=9.0, weight='bold', color='0.2')
# (i) physical connection: leg angle, gusset plate, brace angle, two bolts
ai.text(5, 21.6, 'physical connection', ha='center', va='top', fontsize=8.2, color='0.35')
ai.add_patch(Rectangle((1.3, 12.6), 1.3, 8.2, fc=INK, ec=INK))                                   # leg
ai.add_patch(Polygon([[2.6, 13.6], [2.6, 19.6], [5.6, 18.0], [5.4, 14.4]], fc='#c9ccd1', ec='0.35', lw=0.8))   # gusset plate
th = np.deg2rad(32); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-u[1], u[0]]); p0 = np.array([3.3, 15.6])
br = [p0-0.55*nrm, p0+6.4*u-0.55*nrm, p0+6.4*u+0.55*nrm, p0+0.55*nrm]
ai.add_patch(Polygon(br, fc=RED, ec='#8e2a20', lw=0.8, alpha=0.9))                               # brace angle
for s in (0.9, 2.3):
    c = p0+s*u; ai.add_patch(Circle(c, 0.34, fc='white', ec=INK, lw=1.0)); ai.plot(*c, '.', c=INK, ms=2.5)
ai.text(1.95, 12.3, 'leg', ha='center', va='top', fontsize=7.6, color='0.3')
ai.text(8.6, 20.3, 'brace', ha='center', va='bottom', fontsize=7.6, color=RED)
ai.annotate('bolts', xy=p0+1.6*u-0.45*nrm, xytext=(6.4, 13.2), fontsize=7.6, color='0.25', ha='center',
            arrowprops=dict(arrowstyle='-', color='0.45', lw=0.6))
# (ii) arrow
ai.annotate('', xy=(5, 9.9), xytext=(5, 11.9), arrowprops=dict(arrowstyle='-|>', color='0.35', lw=1.2))
ai.text(5.5, 10.9, 'lumped as', ha='left', va='center', fontsize=7.8, color='0.35', style='italic')
# (iii) model: node - bar k_b - joint (spring + slider, hysteretic) - node, drawn horizontally
y = 7.6; xa, xb, xs0, xs1, xc, xd = 0.9, 3.4, 3.4, 5.4, 6.6, 9.1
ai.plot([xa, xb], [y, y], c=RED, lw=2.4, solid_capstyle='butt')                                  # bar
zz = np.linspace(xs0, xs1, 9); yy = y+np.r_[0, 0.45*(-1)**np.arange(1, 8), 0]
ai.plot(zz, yy, c=INK, lw=1.0)                                                                    # spring
ai.plot([xs1, xc-0.55], [y+0.2, y+0.2], c=INK, lw=1.0); ai.plot([xs1, xs1], [y, y+0.2], c=INK, lw=1.0)
ai.add_patch(Rectangle((xc-0.55, y-0.2), 1.1, 0.8, fc='white', ec=INK, lw=1.0))                  # slider block (series friction element)
ai.plot([xc-0.85, xc+1.3], [y-0.27, y-0.27], c=INK, lw=1.4)                                       # plate it slides on, tied to the right node
ai.plot([xc+1.3, xc+1.3, xd], [y-0.27, y, y], c=INK, lw=1.0)
for xn in (xa, xd): ai.plot(xn, y, 'o', ms=4.5, c=INK, zorder=5)
ai.text(xa, y+0.8, 'node', ha='center', va='bottom', fontsize=7.2, color='0.35'); ai.text(xd, y+0.8, 'node', ha='center', va='bottom', fontsize=7.2, color='0.35')
ai.text((xa+xb)/2, y-0.8, 'brace bar\n$k_b$ (elastic)', ha='center', va='top', fontsize=7.6, color=RED)
ai.text((xs0+xc+0.6)/2, y+1.0, 'joint', ha='center', va='bottom', fontsize=7.8, color=INK, weight='bold')
ai.text(6.1, y-1.3, '$k_j$, slip load $F_y$,\nrate law $h(z,s)$', ha='center', va='top', fontsize=7.6, color=INK)
# (iv) force-slip loop of the joint (Bouc-Wen n=2 shape, schematic)
al = f.add_axes(A(IX+0.95*IW/10, IY+0.75*IH/24, 8.5*IW/10, 4.1*IH/24))
# joint law of the paper (Bouc-Wen n = 2, beta = gamma = 1/2): dz/dx = 1 - |z|^2 (0.5 sign(dx z) + 0.5), x = delta_j/delta_y,
# force/F_y = ALPHA x + (1 - ALPHA) z; two cycles of x = 3 sin, second cycle plotted
xs = 3.0*np.sin(np.linspace(0, 4*np.pi, 4001)); zs = np.zeros_like(xs)
for k in range(1, len(xs)):
    dx = xs[k]-xs[k-1]; z0 = zs[k-1]; zs[k] = z0+dx*(1-z0*z0*(0.5*np.sign(dx*z0)+0.5))
h = len(xs)//2; al.plot(xs[h:], ALPHA*xs[h:]+(1-ALPHA)*zs[h:], c=RED, lw=1.1)
al.axhline(0, c='0.6', lw=0.5); al.axvline(0, c='0.6', lw=0.5); al.set_xticks([]); al.set_yticks([])
for sp in al.spines.values(): sp.set_color('0.6'); sp.set_linewidth(0.6)
al.set_xlabel(r'joint slip $\delta_j$', fontsize=7.4, labelpad=1); al.set_ylabel('joint force', fontsize=7.4, labelpad=1)
al.text(0.03, 0.96, 'slip above $F_y$:\nhysteresis', transform=al.transAxes, ha='left', va='top', fontsize=6.8, color='0.3')
al.patch.set_alpha(0)
# callout from the highlighted joint to the inset
con = ConnectionPatch(xyA=P, coordsA=ax.transData, xyB=(9.7, 17.0), coordsB=ai.transData, color='0.45', lw=0.8, ls='--')
f.add_artist(con)

kb, kj, Fy, xi = params_from_theta(M, THETA_NOM)
K = init_tangent(X, M['conn'], M['dofmap'], M['L0'], kb, M['isj'], kj, Fy, ALPHA, np.array([2.0]), M['ndof'])
Mi = 1/np.sqrt(M['M']); w2, V = np.linalg.eigh(0.5*((Mi[:, None]*K)*Mi[None, :]+((Mi[:, None]*K)*Mi[None, :]).T)); Phi = Mi[:, None]*V
G = (Phi.T@(M['M']*M['r']))**2/np.einsum('ij,i,ij->j', Phi, M['M'], Phi)/(M['M']*M['r']).sum()
sway = [k for k in np.argsort(np.sqrt(w2)) if G[k] > 0.01][:3]
for q, k in enumerate(sway):
    ax = f.add_axes(A(5.75, 4.75, 1.75, 4.25) if q == 0 else A(-0.05+1.42*(q-1), 0.12, 1.5, 3.95)); ph = Phi[:, k]/np.abs(Phi[:, k]).max()*1.1
    Xd = X.copy()
    for n in range(2, X.shape[0]): Xd[n] += ph[M['dofmap'][n]]
    ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.82', linewidths=1.0))
    ax.add_collection(LineCollection([Xd[[i, j]] for i, j in M['conn']], colors=BLUE, linewidths=1.2)); frame(ax)
    ax.set_title('(%s) sway mode %d\n%.2f Hz, %.0f%% mass' % ('bcd'[q], q+1, np.sqrt(w2[k])/2/np.pi, 100*G[k]), fontsize=8.8)
npk = np.array(J['BW n=2']['npk']); norm = matplotlib.colors.Normalize(0, 1.0)
for q, rho in enumerate((0.5, 1.0, 2.0)):
    ax = f.add_axes(A(2.79+1.42*q, 0.12, 1.5, 3.95)); lc = draw_tower(ax, npk[list(RH).index(rho)], plt.cm.inferno_r, norm, lw_el=1.8); frame(ax)
    ax.set_title('(%s) peak $N_e/F_y$\n$\\rho=%g$' % ('efg'[q], rho), fontsize=8.8)
cax = f.add_axes(A(7.18, 0.9, 0.09, 2.4)); cb = f.colorbar(lc, cax=cax); cb.set_label(r'peak brace force / $F_y$', fontsize=8)
save(f, 'fig_tower_model'); print('saved fig_tower_model')
