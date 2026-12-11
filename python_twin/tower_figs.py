"""Figures for the transmission-tower study (paper Section 5.6)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import og_exp_tower as ex
from og_nn import *
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.3, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f)
M = ex.M; X = M['X']; J = json.load(open('tower_ident.json')); RH = np.array(J['rhos']); SENS = json.load(open('tower_sensors.json'))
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

# ---------------- Fig. T1: model, modes, activation ----------------
f = plt.figure(figsize=(13.2, 5.6))
ax = f.add_axes([0.0, 0.05, 0.25, 0.88]); draw_tower(ax); frame(ax)
for i, j in M['conn'][M['isj'] == 1]:
    m = 0.85*X[i]+0.15*X[j]; ax.plot(*m, 'o', ms=3.6, mfc='white', mec=RED, mew=1.0, zorder=4)
for d in ex.LAY_T5:
    n, c = node_of(d); ax.annotate('', xy=(X[n, 0]+1.3, X[n, 1]), xytext=(X[n, 0]+0.15, X[n, 1]), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.4))
for d in GREEDY:
    n, c = node_of(d); ax.plot(X[n, 0], X[n, 1], 's', ms=8, mfc='none', mec=GRN, mew=1.6, zorder=5)
    if c == 1: ax.annotate('', xy=(X[n, 0], X[n, 1]-1.4), xytext=(X[n, 0], X[n, 1]-0.15), arrowprops=dict(arrowstyle='-|>', color=GRN, lw=1.4))
ax.annotate('', xy=(4.6, -0.7), xytext=(-4.6, -0.7), arrowprops=dict(arrowstyle='<|-|>', color='0.5', lw=1.2)); ax.text(0, -1.25, r'$a_g(t)$', ha='center', va='top', color='0.4')
ax.text(-4.5, 25.1, 'conductor', fontsize=7, ha='center', color='0.35'); ax.text(-3.5, 31.0, 'earth wire', fontsize=7, ha='center', color='0.35')
ax.set_title('(a) 30 m tower: 24 bolted braces (o),\nlayout T5 (blue), D-optimal layout (green)', fontsize=8.8)
kb, kj, Fy, xi = params_from_theta(M, THETA_NOM)
K = init_tangent(X, M['conn'], M['dofmap'], M['L0'], kb, M['isj'], kj, Fy, ALPHA, np.array([2.0]), M['ndof'])
Mi = 1/np.sqrt(M['M']); w2, V = np.linalg.eigh(0.5*((Mi[:, None]*K)*Mi[None, :]+((Mi[:, None]*K)*Mi[None, :]).T)); Phi = Mi[:, None]*V
G = (Phi.T@(M['M']*M['r']))**2/np.einsum('ij,i,ij->j', Phi, M['M'], Phi)/(M['M']*M['r']).sum()
sway = [k for k in np.argsort(np.sqrt(w2)) if G[k] > 0.01][:3]
for q, k in enumerate(sway):
    ax = f.add_axes([0.25+0.115*q, 0.05, 0.12, 0.88]); ph = Phi[:, k]/np.abs(Phi[:, k]).max()*1.1
    Xd = X.copy()
    for n in range(2, X.shape[0]): Xd[n] += ph[M['dofmap'][n]]
    ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.82', linewidths=1.0))
    ax.add_collection(LineCollection([Xd[[i, j]] for i, j in M['conn']], colors=BLUE, linewidths=1.2)); frame(ax)
    ax.set_title('(%s) sway mode %d\n%.2f Hz, %.0f%% mass' % ('bcd'[q], q+1, np.sqrt(w2[k])/2/np.pi, 100*G[k]), fontsize=8.8)
npk = np.array(J['BW n=2']['npk']); norm = matplotlib.colors.Normalize(0, 1.0)
for q, rho in enumerate((0.5, 1.0, 2.0)):
    ax = f.add_axes([0.61+0.115*q, 0.05, 0.12, 0.88]); lc = draw_tower(ax, npk[list(RH).index(rho)], plt.cm.inferno_r, norm, lw_el=1.8); frame(ax)
    ax.set_title('(%s) peak $N_e/F_y$\n$\\rho=%g$' % ('efg'[q], rho), fontsize=8.8)
cax = f.add_axes([0.955, 0.25, 0.008, 0.5]); cb = f.colorbar(lc, cax=cax); cb.set_label(r'peak brace force / $F_y$', fontsize=8)
save(f, 'fig_tower_model')

# ---------------- Fig. T2: identifiability on the tower ----------------
F1 = np.load('e1_F.npy'); D12 = json.load(open('o2_dahl.json')); LAY = [0, 4, 8, 10, 6]
lat = {'BW n=2': [1/np.sqrt(F1[0, b][LAY].sum(0)[3, 3]) for b in range(10)], 'BW n=4': [1/np.sqrt(F1[1, b][LAY].sum(0)[3, 3]) for b in range(10)], 'Dahl i=1': D12['-1.0']['sdc']}
COL = {'BW n=2': BLUE, 'BW n=4': '#7b2cbf', 'Dahl i=1': '#e67e22'}; LBL = {'BW n=2': r'Bouc–Wen $m=2$', 'BW n=4': r'Bouc–Wen $m=4$', 'Dahl i=1': r'Dahl $m=1$'}
f, ax = plt.subplots(1, 4, figsize=(15.5, 3.7), gridspec_kw={'width_ratios': [1.2, 1, 1, 1]})
for lab in ('BW n=4', 'BW n=2', 'Dahl i=1'):
    ax[0].loglog(RH, J[lab]['sdc'], 'o-', c=COL[lab], ms=3.5, lw=1.7, label='tower, %s: slope %.2f' % (LBL[lab], J[lab]['slope']))
    ax[0].loglog(RH, lat[lab], '--', c=COL[lab], lw=1.0, alpha=.7)
ax[0].plot([], [], 'k--', lw=1, label='12-DOF lattice (Fig. 3)'); ax[0].axvspan(0.1, 0.75, color='0.93', zorder=0)
ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel(r'sd$(\ln F_y\,|\,$others$)$, layout T5'); ax[0].set_title(r'(a) Scaling $\rho^{-m}$ on the tower'); ax[0].legend(fontsize=6.6); ax[0].grid(alpha=.3, which='both')
for lab, mk, ms, ls in (('BW n=4', 's', 7, '-'), ('BW n=2', 'o', 5, '--'), ('Dahl i=1', '^', 3.5, ':')):
    a = np.array(J[lab]['npk'])[:, M['isj'] == 1]; ax[1].semilogx(RH, (a >= 0.8).mean(1)*24, marker=mk, ls=ls, c=COL[lab], ms=ms, mfc='none' if mk != '^' else COL[lab], label=LBL[lab])
ax[1].set_xlabel(r'activation ratio $\rho$'); ax[1].set_ylabel(r'braces with peak force $\geq0.8F_y$'); ax[1].set_ylim(0, 24.5); ax[1].set_title('(b) Progressive activation of the 24 joints'); ax[1].legend(); ax[1].grid(alpha=.3, which='both')
for lab in ('BW n=4', 'BW n=2', 'Dahl i=1'):
    ax[2].loglog(RH, J[lab]['cond'], 'o-', c=COL[lab], ms=3.5, label=LBL[lab])
ax[2].set_xlabel(r'activation ratio $\rho$'); ax[2].set_ylabel('condition number of F (T5)'); ax[2].set_title('(c) Conditioning'); ax[2].legend(); ax[2].grid(alpha=.3, which='both')
im = ax[3].imshow(np.array(J['BW n=2']['MAC']), cmap='viridis', vmin=0, vmax=1); ax[3].set_xticks(range(10)); ax[3].set_yticks(range(10))
ax[3].set_xticklabels([('%g' % r) for r in RH], rotation=90, fontsize=6.5); ax[3].set_yticklabels([('%g' % r) for r in RH], fontsize=6.5)
ax[3].set_xlabel(r'$\rho$'); ax[3].set_ylabel(r'$\rho$'); ax[3].set_title('(d) MAC of joint-induced response\n(Bouc–Wen $m=2$)', fontsize=9); f.colorbar(im, ax=ax[3], fraction=.046)
plt.tight_layout(); save(f, 'fig_tower_ident')
print('saved T1, T2')
