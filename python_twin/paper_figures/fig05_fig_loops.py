"""Figure 5 of the paper (fig_loops.pdf): joint force-slip loops at rho = 0.5, 2 and 5 (Bouc-Wen n = 2 and Dahl i = 1), and
the force-elongation loop of the most loaded brace at rho = 2 for the true law, the neural closure, the misspecified Dahl
law and the soft PINN.

By default the curves are read from paper_figures/data/cache_loops.npz. The cache holds the arrays that the loop block of
paper_figs.py / paper_figs2.py passes to Axes.plot (x0, y0, ..., x9, y9 in plotting order, and the line styles in 'meta').
They come from a short deterministic simulation (4 s, dt = 0.000625 s) of the 12-DOF lattice at the nominal parameters,
followed by a replay of the joint law along the elongation history of the most loaded brace.

With --simulate the same arrays are recomputed with the repository code (og_nn, og_exp_nn) from
results_o4_main.json and results_softpinn/pinn2_causal100_s0.json (a few seconds, mostly Numba compilation and the
amplitude calibration); the figure is then identical to the one drawn from the cache. Add --save-cache to overwrite paper_figures/data/cache_loops.npz with the recomputed arrays.

Output: paper_figures/out/fig_loops.pdf.
Run from python_twin/:  python paper_figures/fig05_fig_loops.py [--simulate [--save-cache]]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
CACHE = 'paper_figures/data/cache_loops.npz'


def simulate_curves():
    """Recompute the ten plotted curves with the loop block of paper_figs2.py (same calls, same order)."""
    import og_exp_nn as ex
    from og_nn import THETA_NOM, ALPHA, excitation, simulate, params_from_theta, joint_local
    M_ = ex._M; DT = 0.000625; T = 4.0; ALL = np.arange(M_['ndof'])
    O4 = json.load(open('results_o4_main.json')); PINN = json.load(open('results_softpinn/pinn2_causal100_s0.json'))[0]
    def p_of(rec):
        th = THETA_NOM.copy(); th[3] = THETA_NOM[3]+rec['lnFy_err']; return th
    def law_of(rec):
        m = rec['method']
        return np.array([2.0]) if m == 'oracle' else (np.array([-1.0]) if m == 'dahl' else np.r_[0.0, rec['w']])
    def pick(method, rho, seed=0): return [x for x in O4 if x['method'] == method and x['rho'] == rho and x['seed'] == seed][0]
    def elong_np(u):
        d = np.zeros(M_['nb'])
        for e, (i, j) in enumerate(M_['conn']):
            ui = [u[M_['dofmap'][i, c]] if M_['dofmap'][i, c] >= 0 else 0.0 for c in (0, 1)]
            uj = [u[M_['dofmap'][j, c]] if M_['dofmap'][j, c] >= 0 else 0.0 for c in (0, 1)]
            vx = M_['X'][j, 0]+uj[0]-M_['X'][i, 0]-ui[0]; vy = M_['X'][j, 1]+uj[1]-M_['X'][i, 1]-ui[1]
            d[e] = np.hypot(vx, vy)-M_['L0'][e]
        return d
    def joint_history(theta, law, A, off=0.0):
        ns = int(round(T/DT)); t = np.arange(ns+1)*DT; ag = excitation(t, A, off=off)
        Y, _, _, _, ag = simulate(M_, theta, DT, T, A, ALL, nbw=law, off=off); Npk = simulate.last['Npk']
        a = Y-ag[None, :]*M_['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
        for n in range(ns):
            v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
        isj = np.where(M_['isj'] == 1)[0]; e = isj[np.argmax(Npk[isj])]
        el = np.array([elong_np(u[:, k])[e] for k in range(ns+1)])
        return el, e
    def drive_joint(el, e, theta, law):
        kb, kj, Fy, xi = params_from_theta(M_, theta); dj = 0.0; z = 0.0; dprev = 0.0; N = []; D = []
        for d in el:
            n_, _, dj, z = joint_local(d, dprev, dj, z, kb[e], kj[e], Fy, ALPHA, law); dprev = d; N.append(n_); D.append(dj)
        return np.array(N), np.array(D), Fy/kj[e]
    curves = []
    Fy0 = np.exp(THETA_NOM[3])
    for k, rho in enumerate((0.5, 2.0, 5.0)):
        for law, lab, c in ((np.array([2.0]), 'Bouc–Wen $n=2$', 'C0'), (np.array([-1.0]), 'Dahl $i=1$', 'C1')):
            el, e = joint_history(THETA_NOM, law, ex.amplitude(rho))
            N, D, dy = drive_joint(el, e, THETA_NOM, law)
            curves.append((D/dy, N/Fy0, dict(c=c, lw=0.6, label=lab)))
    el, e = joint_history(THETA_NOM, np.array([2.0]), ex.amplitude(2.0))
    for rec, lab, c, ls in ((None, 'truth (Bouc–Wen)', 'k', '-'), (pick('nn', 2.0), 'neural closure', 'C0', '--'),
                            (pick('dahl', 2.0), 'misspecified (Dahl)', 'C1', '-'), (PINN, 'soft PINN (causal + L-BFGS)', 'C3', '-')):
        th = THETA_NOM if rec is None else p_of(rec); law = np.array([2.0]) if rec is None else (law_of(rec) if 'method' in rec and rec['method'] in ('oracle', 'dahl', 'nn') else np.r_[0.0, rec['w']])
        N, D, dy = drive_joint(el, e, th, law)
        curves.append((el/(Fy0/(4*params_from_theta(M_, THETA_NOM)[0][e])), N/Fy0, dict(c=c, ls=ls, lw=0.7 if c != 'C3' else 1.0, label=lab)))
    return curves


if '--simulate' in sys.argv:
    CURVES = simulate_curves()
    if '--save-cache' in sys.argv:
        np.savez(CACHE, **{'x%d' % i: x for i, (x, y, kw) in enumerate(CURVES)}, **{'y%d' % i: y for i, (x, y, kw) in enumerate(CURVES)},
                 meta=json.dumps([kw for x, y, kw in CURVES]))
else:
    C = np.load(CACHE); META = json.loads(str(C['meta']))
    CURVES = [(C['x%d' % i], C['y%d' % i], META[i]) for i in range(10)]

_mt.SHRINK_FACTOR = 0.8
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300})
f = plt.figure(figsize=(6.5, 4.15), layout='constrained')
gs = f.add_gridspec(2, 3, height_ratios=[1, 1.08])
ax = [f.add_subplot(gs[0, k]) for k in range(3)]+[f.add_subplot(gs[1, 0:2])]
lax = f.add_subplot(gs[1, 2]); lax.axis('off')
for i, (x, y, kw) in enumerate(CURVES):
    a = ax[i//2] if i < 6 else ax[3]
    a.plot(x, y, **kw)
for k, rho in enumerate((0.5, 2.0, 5.0)):
    ax[k].set_title(r'(%s) $\rho=%g$' % ('abc'[k], rho)); ax[k].set_xlabel(r'$\delta_j/\delta_y$'); ax[k].grid(alpha=.3)
ax[0].set_ylabel(r'$N/F_y$')
ax[3].set_title(r'(d) same input, $\rho=2$'); ax[3].set_ylabel(r'$N/F_y$'); ax[3].set_xlabel(r'bar elongation $/\delta_y$'); ax[3].grid(alpha=.3)
f.legend(*ax[0].get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False)
lax.legend(*ax[3].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(-0.02, 0.5), frameon=False, borderaxespad=0.0)
f.savefig(OUT+'fig_loops.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_loops')
