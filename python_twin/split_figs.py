"""Figures for the two papers obtained by splitting the combined paper (5 Dec 2026).
Paper A (identifiability, detection, towers): fig_loops_A, fig_tower_results_A, fig_tower_info_A, fig_synthesis_A.
Paper B (closure vs PINN): fig_tower_closure_B.
All panels are redrawn from stored result files with the code of paper_figs2.py, tower_figs3.py, tower_figs5.py
and fig_explain.py; no new computation except re-simulating stored models. Run from python_twin/."""
import os, sys, json, numpy as np, matplotlib
os.chdir(os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.stats import chi2
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
INK, RED, BLUE, GRN, ORG = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22'
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f); print('saved', n, flush=True)
WHICH = sys.argv[1:] or ['loops', 'tres', 'tinfo', 'synth', 'tclos']
TOW = 'results_tower/'
O = json.load(open(TOW+'tower_o4_main.json')); RS = {(x['rho'], x['seed']): x for x in json.load(open(TOW+'tower_o4_restart.json'))}

# ---------------------------------------------------------------- Paper A: loops (a-c of fig_loops)
if 'loops' in WHICH:
    import og_exp_nn as exn
    from og_nn import THETA_NOM, excitation, simulate, params_from_theta, joint_local, ALPHA
    M_ = exn._M; ND = M_['ndof']; DT = 0.000625; T = 4.0; ALL = np.arange(ND)
    def elong_np(u):
        d = np.zeros(M_['nb'])
        for e, (i, j) in enumerate(M_['conn']):
            ui = [u[M_['dofmap'][i, c]] if M_['dofmap'][i, c] >= 0 else 0.0 for c in (0, 1)]
            uj = [u[M_['dofmap'][j, c]] if M_['dofmap'][j, c] >= 0 else 0.0 for c in (0, 1)]
            vx = M_['X'][j, 0]+uj[0]-M_['X'][i, 0]-ui[0]; vy = M_['X'][j, 1]+uj[1]-M_['X'][i, 1]-ui[1]
            d[e] = np.hypot(vx, vy)-M_['L0'][e]
        return d
    def joint_history(theta, law, A):
        ns = int(round(T/DT))
        Y, _, _, _, ag = simulate(M_, theta, DT, T, A, ALL, nbw=law); Npk = simulate.last['Npk']
        a = Y-ag[None, :]*M_['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
        for n in range(ns):
            v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
        isj = np.where(M_['isj'] == 1)[0]; e = isj[np.argmax(Npk[isj])]
        return np.array([elong_np(u[:, k])[e] for k in range(ns+1)]), e
    def drive_joint(el, e, theta, law):
        kb, kj, Fy, xi = params_from_theta(M_, theta); dj = 0.0; z = 0.0; dprev = 0.0; N = []; D = []
        for d in el:
            n_, _, dj, z = joint_local(d, dprev, dj, z, kb[e], kj[e], Fy, ALPHA, law); dprev = d; N.append(n_); D.append(dj)
        return np.array(N), np.array(D), Fy/kj[e]
    f, ax = plt.subplots(1, 3, figsize=(6.6, 2.3)); Fy0 = np.exp(THETA_NOM[3])
    for k, rho in enumerate((0.5, 2.0, 5.0)):
        for law, lab, c in ((np.array([2.0]), 'Bouc–Wen $n=2$', 'C0'), (np.array([-1.0]), 'Dahl $i=1$', 'C1')):
            el, e = joint_history(THETA_NOM, law, exn.amplitude(rho)); N, D, dy = drive_joint(el, e, THETA_NOM, law)
            ax[k].plot(D/dy, N/Fy0, c=c, lw=0.6, label=lab)
        ax[k].set_title(r'(%s) $\rho=%g$' % ('abc'[k], rho)); ax[k].set_xlabel(r'$\delta_j/\delta_y$'); ax[k].grid(alpha=.3)
    ax[0].set_ylabel(r'$N/F_y$'); ax[0].legend(fontsize=6.5, loc='upper left'); f.tight_layout(); save(f, 'fig_loops_A')

# ---------------------------------------------------------------- Paper A: tower results without the closure panel
if 'tres' in WHICH:
    S = json.load(open(TOW+'tower_sensors.json')); Hh = json.load(open(TOW+'tower_het.json'))
    f, ax = plt.subplots(1, 3, figsize=(12.2, 3.7))
    k5 = [s for s in S if s['k'] == 5]; r = [s['rho'] for s in k5]
    ax[0].loglog(r, [s['sd_best'] for s in k5], 's-', c=GRN, label='D-optimal (greedy = exhaustive)')
    ax[0].loglog(r, [s['sd_T5'] for s in k5], 'o-', c=BLUE, label='layout T5 (legs only)')
    ax[0].loglog(r, [s['sd_median_random'] for s in k5], '^--', c='0.5', label='median of random layouts')
    ax[0].set_xticks([0.5, 0.75, 1, 2, 4]); ax[0].set_xticklabels(['0.5', '0.75', '1', '2', '4']); ax[0].minorticks_off(); ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel(r'CRLB sd$(\ln F_y)$, 5 sensors'); ax[0].set_title('(a) Sensor placement on the tower'); ax[0].legend(); ax[0].grid(alpha=.3, which='both')
    mk = {0.1: 'o', 0.2: 's', 0.3: '^'}; cr = {0.75: '#8e44ad', 2.0: BLUE, 5.0: RED}
    for q in Hh: ax[1].scatter(q['wmean_lnf'], q['lnFy_err'], marker=mk[q['cov']], c=cr[q['rho']], s=22, alpha=.85)
    lim = [-0.55, 0.15]; ax[1].plot(lim, lim, 'k--', lw=0.8); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    for rho, c in cr.items(): ax[1].scatter([], [], c=c, label=r'$\rho=%g$' % rho)
    for cv, m_ in mk.items(): ax[1].scatter([], [], marker=m_, c='0.4', label='COV %.0f%%' % (100*cv))
    ax[1].set_xlabel(r'activity-weighted mean of $\ln(F_{y,e}/F_y)$'); ax[1].set_ylabel(r'identified $\ln F_y$ error (common-$F_y$ model)')
    ax[1].set_title('(b) Joint-to-joint scatter of $F_y$'); ax[1].legend(fontsize=6.4, ncol=2, loc='lower right'); ax[1].grid(alpha=.3)
    for rho, c in cr.items():
        for i, cv in enumerate((0.1, 0.2, 0.3)):
            v = [q['cost_floor'] for q in Hh if q['rho'] == rho and q['cov'] == cv]
            ax[2].scatter(np.full(len(v), i+{0.75: -0.2, 2.0: 0, 5.0: 0.2}[rho]), v, c=c, s=20, label=r'$\rho=%g$' % rho if i == 0 else None)
    ax[2].axhline(1.5, c='k', ls='--', lw=0.8); ax[2].text(2.45, 1.62, 'fit threshold', ha='right', fontsize=7)
    ax[2].set_yscale('log'); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(['COV 10%', 'COV 20%', 'COV 30%']); ax[2].set_ylabel('final cost / noise floor')
    ax[2].set_title('(c) Misfit of the common-$F_y$ model'); ax[2].legend(fontsize=7); ax[2].grid(alpha=.3, which='both')
    plt.tight_layout(); save(f, 'fig_tower_results_A')

# ---------------------------------------------------------------- Paper A: tower information (top row of fig_tower_info)
if 'tinfo' in WHICH:
    import og_exp_tower as ext
    M = ext.M; X = M['X']; RH = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; F = np.load(TOW+'tower_F.npy')[0]
    f = plt.figure(figsize=(11.5, 4.9)); gs = f.add_gridspec(1, 3, wspace=0.45, width_ratios=[0.8, 0.8, 1.25])
    for q, rho in enumerate((0.75, 2.0)):
        ax = f.add_subplot(gs[0, q]); Fr = F[RH.index(rho)]; info = np.array([Fr[i][3, 3] for i in range(M['ndof'])]); L = np.sqrt(info/info.max())*4.0
        ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.75', linewidths=0.9))
        for n in range(2, X.shape[0]):
            for c in (0, 1):
                d = M['dofmap'][n, c]; dx, dy_ = (L[d], 0) if c == 0 else (0, L[d])
                if L[d] > 0.05: ax.annotate('', xy=(X[n, 0]+dx, X[n, 1]+dy_), xytext=(X[n, 0], X[n, 1]), arrowprops=dict(arrowstyle='-|>', color=BLUE if c == 0 else RED, lw=1.6, mutation_scale=9))
        ax.plot([-4, 4], [0, 0], c=INK, lw=1); ax.set_xlim(-5.0, 9.0); ax.set_ylim(-1, 32); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title('(%s) information on $\\ln F_y$\nper channel, $\\rho=%g$' % ('ab'[q], rho), fontsize=8.8)
    f.text(0.10, 0.04, 'arrow length $\\propto\\sqrt{F_{i,44}}$; blue: horizontal, red: vertical channel', fontsize=7.2, color='0.3')
    TT = json.load(open(TOW+'tower_T.json')); ax = f.add_subplot(gs[0, 2]); Ts = TT['T']
    Z = np.array([[s[3] for s in TT['sd'][str(T)]] for T in Ts]); Rg, Tg = np.meshgrid(RH, Ts)
    cs = ax.contourf(Rg, Tg, np.log10(Z), levels=np.arange(-4, 2.01, 0.5), cmap='viridis_r'); cb = f.colorbar(cs, ax=ax); cb.set_label(r'$\log_{10}$ sd$(\ln F_y)$, T5, 3% noise', fontsize=7.5)
    cl = ax.contour(Rg, Tg, np.log10(Z), levels=[-2, np.log10(0.03), -1], colors='w', linewidths=1.2); ax.clabel(cl, fmt={-2: '0.01', np.log10(0.03): '0.03', -1: '0.1'}, fontsize=7)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_yticks(Ts); ax.set_yticklabels(['%g' % t for t in Ts]); ax.minorticks_off()
    ax.set_xticks([0.1, 0.35, 1, 2, 8]); ax.set_xticklabels(['0.1', '0.35', '1', '2', '8']); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel('record length T [s]'); ax.set_title('(c) Identifiability vs record length')
    save(f, 'fig_tower_info_A')

# ---------------------------------------------------------------- Paper A: regime synthesis with panel (d) limited to fixed laws
if 'synth' in WHICH:
    import og_exp_tower as ext
    from og_nn import params_from_theta, init_tangent, rayleigh, ALPHA
    Zs = np.load('results_explain/sens_tower.npz'); RH = list(Zs['rhos'])
    TI = json.load(open(TOW+'tower_ident.json')); TB = json.load(open('results_theory/theoryB_tower.json')); LT = json.load(open('results_regime/lintest_tower.json'))
    TC = json.load(open('results_theory/theoryC_tower.json'))
    Rr = np.array(RH); f, ax = plt.subplots(2, 3, figsize=(14.5, 7.4), sharex=True); ax = ax.ravel()
    def bands(a_):
        a_.axvspan(0.08, 0.47, color='#eef2f7', zorder=0); a_.axvspan(0.47, 1.0, color='#fff3e0', zorder=0); a_.axvspan(1.0, 9, color='#eaf3ea', zorder=0)
        a_.set_xscale('log'); a_.set_xlim(0.08, 9); a_.grid(alpha=.3, which='both')
    npk = np.array(TI['BW n=2']['npk'])[:, 16:40]
    bands(ax[0]); ax[0].plot(Rr, (npk >= 0.8).sum(1), 'o-', c=INK, label=r'peak $\geq0.8F_y$'); ax[0].plot(Rr, (npk >= 0.5).sum(1), 's--', c='0.5', ms=3.5, label=r'peak $\geq0.5F_y$')
    ax[0].set_ylabel('number of braces (of 24)'); ax[0].set_title('(a) Joints that approach slip'); ax[0].legend(loc='center left')
    ax[0].text(0.11, 15, 'stick', fontsize=9, color='0.35', weight='bold'); ax[0].text(0.52, 15, 'onset', fontsize=9, color='#b35c00', weight='bold'); ax[0].text(1.6, 15, 'slip', fontsize=9, color=GRN, weight='bold')
    bands(ax[1]); x = [q for q in TB if q['law'] == 2.0]
    ax[1].loglog(Rr, [s[3] for s in TI['BW n=2']['sd']], 'o-', c=INK, label=r'all 5 parameters unknown')
    ax[1].loglog(Rr, [q['I_k']**-0.5 for q in x], 's-', c=BLUE, label=r'$\kappa$ known (Cor. 1)'); ax[1].loglog(Rr, TI['BW n=2']['sdc'], '^:', c='0.5', label='all others known')
    ax[1].axhspan(0.01, 0.1, color='k', alpha=.06); ax[1].text(0.09, 0.03, r'$\tau\in[0.01,0.1]$', fontsize=7); ax[1].set_ylabel(r'Cramér–Rao sd$(\ln F_y)$'); ax[1].set_title('(b) Can the slip load be determined?'); ax[1].legend(loc='upper right')
    bands(ax[2]); med = [np.median([q['cost_floor'] for q in LT if q['law'] == 2.0 and q['rho'] == r]) for r in RH]
    ax[2].loglog(Rr, med, 'o-', c=INK, label='best linear fit'); ax[2].axhline(1.5, c='k', ls='--', lw=0.8); ax[2].axhline(chi2.ppf(1-1e-3, 8002)/8005, c=RED, ls=':', lw=1)
    ax[2].text(0.09, 1.65, 'threshold 1.5', fontsize=7); ax[2].text(0.09, 1.07, r'threshold $\alpha=10^{-3}$', fontsize=7, color=RED)
    ax[2].set_ylabel('cost / noise floor'); ax[2].set_title('(c) Does a linear model still fit? (detector)')
    bands(ax[3])
    for meth, c_, lab in (('oracle', '0.4', 'true law, $F_y$ fitted'), ('dahl', ORG, 'misspecified (Dahl), $F_y$ fitted')):
        rr = sorted(set(q['rho'] for q in O)); mv = [np.median([q['heldout'] for q in O if q['method'] == meth and q['rho'] == r]) for r in rr]
        ax[3].loglog(rr, mv, 'o-', c=c_, label=lab)
    ax[3].axhline(0.03, c='k', ls=':', lw=0.8); ax[3].text(0.09, 0.034, 'noise level', fontsize=7); ax[3].set_ylabel('held-out relative error'); ax[3].set_xlabel(r'activation ratio $\rho$'); ax[3].set_title('(d) Does a fitted joint law predict?'); ax[3].legend(loc='upper left', fontsize=6.6)
    bands(ax[4]); rr = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]; N = TC['2.0']['N']; cs_ = chi2.ppf(1-1e-3, N-1)/N
    cm = [100*np.sqrt(np.expm1(min((N*(cs_-1)+1)/TC[str(r)]['trG'], 50))) for r in rr]
    ax[4].loglog(rr, cm, 'o-', c=INK); ax[4].axhspan(10, 30, color=GRN, alpha=.08); ax[4].text(0.36, 13, 'typical bolt-preload scatter', fontsize=7)
    ax[4].set_ylim(0.5, 300); ax[4].set_ylabel('smallest detectable COV [%]'); ax[4].set_xlabel(r'activation ratio $\rho$'); ax[4].set_title('(e) Can joint-to-joint scatter be seen?')
    bands(ax[5]); Mm = ext.M; fr, zt = [], []
    for r in RH:
        th = np.array(np.median([q['theta'] for q in LT if q['law'] == 2.0 and q['rho'] == r], axis=0)); k1, k2, F1, x1 = params_from_theta(Mm, th)
        K = init_tangent(Mm['X'], Mm['conn'], Mm['dofmap'], Mm['L0'], k1, Mm['isj'], k2, F1, ALPHA, np.array([2.0]), Mm['ndof']); fr.append(rayleigh(K, Mm['M'], x1)[1][0]); zt.append(100*x1)
    ax[5].plot(Rr, fr, 'o-', c=BLUE); a2 = ax[5].twinx(); a2.plot(Rr, zt, 's--', c=RED); ax[5].set_ylabel('equivalent first frequency [Hz]', color=BLUE); a2.set_ylabel('equivalent damping [%]', color=RED)
    ax[5].set_xlabel(r'activation ratio $\rho$'); ax[5].set_title('(f) What a modal test would see')
    plt.tight_layout(); save(f, 'fig_synthesis_A')

# ---------------------------------------------------------------- Paper B: closure on the tower
if 'tclos' in WHICH:
    import og_exp_tower as ext
    from og_nn import THETA_NOM, hlaw
    f = plt.figure(figsize=(14.0, 7.6)); gs = f.add_gridspec(2, 4, hspace=0.36, wspace=0.45)
    ax = f.add_subplot(gs[0, 0:2])
    meth = [('oracle', 'oracle (true law)', '0.35'), ('dahl', 'misspecified (Dahl)', ORG), ('nn', 'neural closure', GRN)]
    rhos = sorted(set(x['rho'] for x in O))
    for j, (m, lab, c) in enumerate(meth):
        for i, rho in enumerate(rhos):
            v = [x for x in O if x['method'] == m and x['rho'] == rho]
            ok = [RS.get((x['rho'], x['seed']), x)['heldout'] if m == 'nn' else x['heldout'] for x in v]; bad = [x['heldout'] for x in v if m == 'nn' and x['cost']/x['cost_floor'] >= 1.5]
            xx = i+(j-1)*0.22
            ax.scatter(np.full(len(ok), xx), ok, c=c, s=26, label=lab if i == 0 else None, zorder=3)
            ax.scatter(np.full(len(bad), xx), bad, facecolors='none', edgecolors=c, s=26, marker='o', zorder=3, label=(lab+', stalled first try') if (i == 0 and m == 'nn') else None)
    ax.set_yscale('log'); ax.set_xticks(range(len(rhos))); ax.set_xticklabels([r'$\rho=%g$' % x for x in rhos]); ax.set_ylabel('held-out relative error')
    ax.set_title('(a) Held-out error on the tower (T5, 3 realisations)'); ax.legend(fontsize=6.6); ax.grid(alpha=.3, which='both')
    ax = f.add_subplot(gs[0, 2:4]); z = np.linspace(-0.98, 0.98, 241)
    def hcurve(P, s): return np.array([hlaw(float(s), zz, 1.0, P)[0] for zz in z])
    for s, ls in ((1, '-'), (-1, '--')):
        ax.plot(z, hcurve(np.array([2.0]), s), c='k', lw=2.4, ls=ls, alpha=.35, label='true Bouc–Wen' if s == 1 else None)
        ax.plot(z, hcurve(np.array([-1.0]), s), c=ORG, lw=1.0, ls=ls, label='Dahl (start)' if s == 1 else None)
        for rho, c in ((2.0, GRN), (5.0, BLUE)):
            for x in [RS.get((y['rho'], y['seed']), y) for y in O if y['method'] == 'nn' and y['rho'] == rho]:
                ax.plot(z, hcurve(np.r_[0.0, x['w']], s), c=c, lw=0.9, ls=ls, alpha=.8, label=(r'closure, $\rho=%g$' % rho) if (s == 1 and x['seed'] == 0) else None)
    ax.set_xlabel(r'hysteretic variable $z$'); ax.set_ylabel(r'rate factor $h(z,s)$'); ax.set_ylim(-0.05, 2.1); ax.set_title('(b) Learned joint law (solid: loading, dashed: unloading)')
    ax.legend(fontsize=6.8, loc='upper center'); ax.grid(alpha=.3)
    OFF = 0.37; rho = 2.0; Ah = ext.amplitude(rho, OFF); ch = ext.LAY_T5[-1]
    Yt = ext.truth_data(THETA_NOM, Ah, off=OFF, nbw=np.array([2.0]))
    def th_of(e): t = THETA_NOM.copy(); t[3] += e; return t
    nn = RS.get((2.0, 0), [x for x in O if x['method'] == 'nn' and x['rho'] == 2.0 and x['seed'] == 0][0])
    dh = [x for x in O if x['method'] == 'dahl' and x['rho'] == 2.0 and x['seed'] == 0][0]
    lt = [x for x in json.load(open('results_regime/lintest_tower.json')) if x['law'] == 2.0 and x['rho'] == 2.0 and x['seed'] == 0][0]
    models = [('neural closure', ext.model_output(th_of(nn['lnFy_err']), Ah, ext.ALL, off=OFF, nbw=np.r_[0.0, nn['w']]), GRN),
              ('misspecified (Dahl)', ext.model_output(th_of(dh['lnFy_err']), Ah, ext.ALL, off=OFF, nbw=np.array([-1.0])), ORG),
              ('best linear model', ext.model_output(np.array(lt['theta']), Ah, ext.ALL, off=OFF, nbw=np.array([2.0])), '0.5')]
    t = np.arange(Yt.shape[1])/ext.CFG['fs']; w = (t > 1.6) & (t < 4.6)
    ax = f.add_subplot(gs[1, 0:2]); ax.plot(t[w], Yt[ch, w], c='k', lw=2.2, alpha=.35, label='truth')
    for lab, Yp, c in models: ax.plot(t[w], Yp[ch, w], c=c, lw=0.9, label='%s (rel. error %.1e)' % (lab, np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
    ax.set_xlabel('time [s]'); ax.set_ylabel(r'acceleration at 30 m [m/s$^2$]'); ax.set_title(r'(c) Held-out record, $\rho=2$ (top sensor of T5)'); ax.set_ylim(-7, 8); ax.legend(fontsize=6.4, loc='upper right', ncol=2); ax.grid(alpha=.3)
    ax = f.add_subplot(gs[1, 2:4])
    for lab, Yp, c in models: ax.semilogy(t[w], np.abs(Yp[ch, w]-Yt[ch, w])+1e-6, c=c, lw=0.8, label=lab)
    ax.axhline(0.03*np.sqrt(np.mean(Yt**2)), c='k', ls=':', lw=1, label='noise level (3% rms)')
    ax.set_xlabel('time [s]'); ax.set_ylabel(r'|error| [m/s$^2$]'); ax.set_ylim(1e-4, 10); ax.set_title('(d) Error on the held-out record'); ax.legend(fontsize=6.8, ncol=2, loc='upper right'); ax.grid(alpha=.3, which='both')
    for lab, Yp, c in models: print(lab, 'held-out rel. error %.2e' % (np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
    save(f, 'fig_tower_closure_B')
