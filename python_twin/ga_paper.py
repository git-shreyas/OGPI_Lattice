"""Graphical abstract for the combined paper (Elsevier: landscape, readable at ~13 cm width)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import og_exp_nn as ex
from og_nn import *
OUT = '../figures/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'mathtext.fontset': 'dejavusans'})
BLUE, RED, INK, GREY = '#1f5fa8', '#c0392b', '#1d2733', '#8a96a3'
M_ = ex._M; DT = 0.000625; T = 4.0; ALL = np.arange(M_['ndof'])
O4 = json.load(open('results_o4_main.json')); PINN = json.load(open('results_softpinn/pinn2_causal100_s0.json'))[0]
def rec(method, rho=2.0, seed=0): return [x for x in O4 if x['method'] == method and x['rho'] == rho and x['seed'] == seed][0]
def theta_of(r): th = THETA_NOM.copy(); th[3] += r['lnFy_err']; return th

# ---- joint elongation history of the true lattice at rho = 2 (Newmark trajectory reconstructed from accelerations) ----
def elong_np(u, e):
    i, j = M_['conn'][e]; g = lambda n, c: u[M_['dofmap'][n, c]] if M_['dofmap'][n, c] >= 0 else 0.0
    vx = M_['X'][j, 0]+g(j, 0)-M_['X'][i, 0]-g(i, 0); vy = M_['X'][j, 1]+g(j, 1)-M_['X'][i, 1]-g(i, 1)
    return np.hypot(vx, vy)-M_['L0'][e]
A = ex.amplitude(2.0); Y, _, _, _, ag = simulate(M_, THETA_NOM, DT, T, A, ALL, nbw=np.array([2.0])); Npk = simulate.last['Npk']
a = Y-ag[None, :]*M_['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
for n in range(a.shape[1]-1):
    v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
isj = np.where(M_['isj'] == 1)[0]; E = isj[np.argmax(Npk[isj])]
EL = np.array([elong_np(u[:, k], E) for k in range(u.shape[1])])
def loop(theta, law):
    kb, kj, Fy, _ = params_from_theta(M_, theta); dj = z = dprev = 0.0; N = []
    for d in EL:
        n_, _, dj, z = joint_local(d, dprev, dj, z, kb[E], kj[E], Fy, ALPHA, law); dprev = d; N.append(n_)
    return np.array(N)
Fy0 = np.exp(THETA_NOM[3]); dy0 = Fy0/(4*params_from_theta(M_, THETA_NOM)[0][E])
N_true = loop(THETA_NOM, np.array([2.0])); N_nn = loop(theta_of(rec('nn')), np.r_[0.0, rec('nn')['w']]); N_pinn = loop(theta_of(PINN), np.r_[0.0, PINN['w']])

# ---- identifiability curves ----
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); LAY = [0, 4, 8, 10, 6]
F1 = np.load('e1_F.npy'); D = json.load(open('o2_dahl.json'))
sdc = lambda Fs: np.array([1/np.sqrt(F[3, 3]) for F in Fs])
curves = [(r'Bouc–Wen, $m=4$', sdc([F1[1, b][LAY].sum(0) for b in range(10)]), '#7b2cbf', '−4.35'),
          (r'Bouc–Wen, $m=2$', sdc([F1[0, b][LAY].sum(0) for b in range(10)]), BLUE, '−2.39'),
          (r'Dahl, $m=1$', np.array(D['-1.0']['sdc']), '#e67e22', '−1.13')]

# ================================= canvas =================================
fig = plt.figure(figsize=(13.3, 5.3), dpi=300); fig.patch.set_facecolor('white')
root = fig.add_axes([0, 0, 1, 1]); root.axis('off'); root.set_xlim(0, 133); root.set_ylim(0, 53)
def panel(x, y, w, h, fc='#f6f8fb', ec='#d5dce4'):
    root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.6', fc=fc, ec=ec, lw=1.0))
root.text(66.5, 50.3, 'Learning bolt-slip hysteresis in steel lattices from five virtual accelerometers', ha='center', va='center', fontsize=15.5, weight='bold', color=INK)

# ---- (1) problem ----
panel(1.5, 8.2, 25.5, 38.5)
root.text(14.25, 44.2, '1  The problem', ha='center', fontsize=11.5, weight='bold', color=INK)
ax = fig.add_axes([0.025, 0.24, 0.17, 0.57]); ax.axis('off')
X = M_['X']
for e, (i, j) in enumerate(M_['conn']):
    jt = M_['isj'][e] == 1; ax.plot(X[[i, j], 0], X[[i, j], 1], '-', c=RED if jt else INK, lw=1.6 if jt else 3.2, solid_capstyle='round', zorder=1)
    if jt: m = 0.8*X[i]+0.2*X[j]; ax.plot(*m, 'o', ms=6.5, mfc='white', mec=RED, mew=1.6, zorder=3)
ax.plot(X[:, 0], X[:, 1], 'o', c=INK, ms=6, zorder=2)
for n in (2, 4, 6, 5, 7):
    s = 1 if X[n, 0] > 1 else -1; ax.annotate('', xy=(X[n, 0]+0.42*s, X[n, 1]), xytext=(X[n, 0]+0.08*s, X[n, 1]), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.6))
ax.plot([-0.5, 2.5], [0, 0], c=INK, lw=1.2); ax.annotate('', xy=(2.4, -0.33), xytext=(-0.4, -0.33), arrowprops=dict(arrowstyle='<|-|>', color=GREY, lw=1.4))
ax.text(1.0, -0.62, r'ground motion $a_g(t)$', ha='center', fontsize=9, color=GREY); ax.set_xlim(-0.75, 2.75); ax.set_ylim(-0.8, 4.7); ax.set_aspect('equal')
root.text(14.25, 9.7, 'unknown slip load $F_y$ and joint law\n8 bolted braces (o), 5 virtual sensors (→)', ha='center', fontsize=8.8, color=INK, linespacing=1.4)

# ---- (2) two ways of learning ----
panel(29.5, 8.2, 62.0, 38.5)
root.text(60.5, 41.0, r'input: 5 simulated noisy accelerations ($\rho=2$)     unknowns: slip load $F_y$ + 25 closure weights', ha='center', va='center', fontsize=8.8, color=GREY)
root.text(60.5, 44.2, '2  Two ways to learn the joint law (same data, same unknowns)', ha='center', fontsize=11.5, weight='bold', color=INK)
for yy, col, ttl, l1, l2, verdict, res in (
        (25.6, BLUE, 'Operator-guided neural closure', r'exact solver: $\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{B}(\mathbf{u})^{\!\top}\mathbf{N}=-\mathbf{M}\mathbf{r}a_g$', r'25-weight network replaces only the joint rate law $h_{\mathbf{w}}(z,s)$', '✓', r'$F_y$ recovered   held-out error $3\times10^{-3}$'),
        (10.4, RED, 'Soft-penalty PINN', r'network $t\mapsto(\mathbf{u},\delta_j,z)$, equations only as penalties', 'residual → 0, data fit at noise level ...', '✗', r'$F_y$ inflated 30–100×   held-out error 0.6–1.0')):
    root.add_patch(FancyBboxPatch((31.3, yy), 37.2, 13.4, boxstyle='round,pad=0.4,rounding_size=1.2', fc='white', ec=col, lw=1.8))
    root.text(32.6, yy+11.0, ttl, fontsize=10.6, weight='bold', color=col, va='center')
    root.text(32.6, yy+7.5, l1, fontsize=7.9, color=INK, va='center'); root.text(32.6, yy+4.9, l2, fontsize=7.9, color=INK, va='center')
    root.text(32.6, yy+1.8, res, fontsize=8.6, color=col, weight='bold', va='center')
    root.text(66.4, yy+11.0, verdict, fontsize=19, color=col, weight='bold', va='center', ha='center')
for k, (yy, Nm, col, lab) in enumerate(((25.6, N_nn, BLUE, 'learned closure'), (10.4, N_pinn, RED, 'PINN-identified joint'))):
    ax = fig.add_axes([0.528, (yy+0.6)/53, 0.148, 12.4/53])
    ax.plot(EL/dy0, N_true/Fy0, c=INK, lw=2.6, alpha=.35, label='true joint'); ax.plot(EL/dy0, Nm/Fy0, c=col, lw=1.1, ls='--' if k == 0 else '-', label=lab)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_color('#d5dce4') for s in ax.spines.values()]
    ax.legend(fontsize=6.6, loc='upper left', frameon=False, handlelength=1.6)
    ax.set_xlabel('slip', fontsize=7.5, labelpad=1); ax.set_ylabel('force', fontsize=7.5, labelpad=1)

# ---- (3) identifiability ----
panel(94.0, 8.2, 37.5, 38.5)
root.text(112.75, 44.2, '3  Why: identifiability vs. loading', ha='center', fontsize=11.5, weight='bold', color=INK)
ax = fig.add_axes([0.745, 0.235, 0.225, 0.52])
ax.axvspan(0.08, 0.9, color='#fdecea', zorder=0); ax.axvspan(0.9, 9, color='#eaf3ea', zorder=0)
ax.text(0.28, 1.3e2, 'stick: $F_y$ hidden', ha='center', va='center', fontsize=8.6, color=RED, weight='bold')
ax.text(2.9, 1.3e2, 'slip: identifiable', ha='center', va='center', fontsize=8.6, color='#2e7d32', weight='bold')
for lab, s, c, slope in curves:
    ax.loglog(RH, s, 'o-', c=c, ms=3.5, lw=1.8, label='%s  (slope %s)' % (lab, slope))
ax.set_xlim(0.08, 9); ax.set_ylim(1e-4, 3e2)
ax.set_xlabel(r'activation ratio $\rho$ = peak joint force / $F_y$', fontsize=8.5); ax.set_ylabel(r'uncertainty of $\ln F_y$', fontsize=8.5)
ax.tick_params(labelsize=7.5); ax.legend(fontsize=6.8, loc='upper right', bbox_to_anchor=(1.0, 0.89), frameon=True, framealpha=.95, edgecolor='#d5dce4')
root.text(112.75, 41.2, r'uncertainty $\propto\rho^{-m}$,  $m$ = order of pre-yield nonlinearity', ha='center', va='center', fontsize=8.6, color=INK)

# ---- take-home banner ----
root.add_patch(FancyBboxPatch((1.5, 1.0), 130.0, 5.2, boxstyle='round,pad=0.4,rounding_size=1.4', fc=INK, ec=INK))
root.text(66.5, 3.6, 'Take-home:  hard-wire the structural operator instead of penalising it  —  and excite the joints beyond their slip threshold.',
          ha='center', va='center', fontsize=11.2, color='white', weight='bold')
fig.savefig(OUT+'graphical_abstract.png', dpi=300); fig.savefig(OUT+'graphical_abstract.pdf')
print('saved')
