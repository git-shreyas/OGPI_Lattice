"""Explanatory figures: mechanism (Lemma 1 + linearity test), cost landscape (Corollary 1), regime synthesis (tower)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.3, 'legend.fontsize': 7.0, 'savefig.dpi': 300})
BLUE, RED, GRN, ORG, INK = '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#1d2733'
KAP = 4.0; a = KAP/(1+KAP); m = 2; fs = 200.0
Z = np.load('results_explain/sens_tower.npz'); RH = list(Z['rhos'])
# ------------------------------------------------------------------ Fig. M: mechanism
f = plt.figure(figsize=(14.5, 6.9)); gs = f.add_gridspec(2, 4, hspace=0.45, wspace=0.32)
t = np.arange(Z['D'].shape[2])/fs; w = (t > 1.6) & (t < 4.6); ch = -1
for k, rho in enumerate((0.2, 2.0)):
    i = RH.index(rho); D, sF, sv = Z['D'][i], Z['sF'][i], Z['sv'][i]; sc = np.abs(D[ch, w]).max()
    ax = f.add_subplot(gs[0, k])
    ax.plot(t[w], D[ch, w]/sc, c=INK, lw=2.2, alpha=.35, label=r'joint-induced response $\mathbf{D}$')
    ax.plot(t[w], -sF[ch, w]/(m*sc), c=BLUE, lw=1.0, label=r'$-\mathbf{s}_F/m$ (slip load)')
    ax.plot(t[w], -sv[ch, w]/(a*sc), c=RED, lw=1.0, ls='--', label=r'$-\mathbf{s}_v/a$ (joint stiffness along $\mathbf{v}$)')
    cF = np.corrcoef(-sF.ravel(), D.ravel())[0, 1]; cv = np.corrcoef(-sv.ravel(), D.ravel())[0, 1]
    ax.set_title(r'(%s) $\rho=%g$: %s' % ('ab'[k], rho, 'three curves coincide (stick)' if rho < 1 else 'curves separate (slip)'))
    ax.text(0.02, 0.04, r'corr$(-\mathbf{s}_F,\mathbf{D})=%.4f$' '\n' r'corr$(-\mathbf{s}_v,\mathbf{D})=%.4f$' % (cF, cv), transform=ax.transAxes, fontsize=7.2, va='bottom',
            bbox=dict(fc='white', ec='0.8', alpha=.9))
    ax.set_xlabel('time [s]'); ax.set_ylabel('normalised, top sensor of T5'); ax.grid(alpha=.3)
    if k == 0: ax.legend(fontsize=6.4, loc='upper right')
ax = f.add_subplot(gs[0, 2:4])
cF = [np.corrcoef(-Z['sF'][i].ravel(), Z['D'][i].ravel())[0, 1] for i in range(len(RH))]
cv = [np.corrcoef(-Z['sv'][i].ravel(), Z['D'][i].ravel())[0, 1] for i in range(len(RH))]
nF = [np.linalg.norm(Z['sF'][i])/(m*np.linalg.norm(Z['D'][i])) for i in range(len(RH))]
nv = [np.linalg.norm(Z['sv'][i])/(a*np.linalg.norm(Z['D'][i])) for i in range(len(RH))]
ax.semilogx(RH, cF, 'o-', c=BLUE, label=r'corr$(-\mathbf{s}_F,\mathbf{D})$'); ax.semilogx(RH, cv, 's-', c=RED, label=r'corr$(-\mathbf{s}_v,\mathbf{D})$')
ax.semilogx(RH, nF, 'o:', c=BLUE, mfc='none', label=r'$\|\mathbf{s}_F\|/(m\|\mathbf{D}\|)$'); ax.semilogx(RH, nv, 's:', c=RED, mfc='none', label=r'$\|\mathbf{s}_v\|/(a\|\mathbf{D}\|)$')
ax.axhline(1, c='k', lw=0.8); ax.axvspan(0.08, 0.75, color='#eef2f7', zorder=0); ax.text(0.12, 0.08, 'stick: $\\mathbf{s}_F$ and $\\mathbf{s}_v$ parallel to $\\mathbf{D}$;\nsize ratios $\\to1$ as $\\rho\\to0$\n(corrections $O(\\rho^m)$)', fontsize=7.5, color='0.3')
ax.set_ylim(0, 1.7); ax.set_xlim(0.08, 9); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_title('(c) Lemma 1 across activation levels (all T5 channels)'); ax.legend(fontsize=6.8, loc='center right'); ax.grid(alpha=.3, which='both')
LR = json.load(open('results_explain/linres_tower.json'))
for k, rho in enumerate((0.5, 0.75, 1.0, 1.5)):
    q = LR[str(rho)]; r = np.array(q['r']); dc = np.array(q['dclean']); tt = np.arange(r.size)/fs; ww = (tt > 1.6) & (tt < 4.6); s = q['sig']
    ax = f.add_subplot(gs[1, k]); ax.fill_between(tt[ww], -2*s, 2*s, color='0.88', label=r'$\pm2\sigma$ noise band')
    ax.plot(tt[ww], r[ww], c='0.55', lw=0.5, label='residual (noisy data)'); ax.plot(tt[ww], dc[ww], c=RED, lw=1.1, label='unexplained by any linear model')
    ax.set_title(r'(%s) $\rho=%g$: $c_{\mathrm{lin}}=%.2f$' % ('defg'[k], rho, q['c'])); ax.set_xlabel('time [s]'); ax.grid(alpha=.3)
    lim = max(4*s, 1.15*np.abs(dc[ww]).max()); ax.set_ylim(-lim, lim)
    if k == 0: ax.set_ylabel(r'best-linear-fit residual [m/s$^2$]'); ax.legend(fontsize=6.2, loc='upper right')
f.savefig(OUT+'fig_mechanism.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_mechanism.png', bbox_inches='tight'); plt.close(f)
# ------------------------------------------------------------------ Fig. L: cost landscape
LS = json.load(open('results_explain/landscape_tower.json')); f, ax = plt.subplots(1, 3, figsize=(14.0, 4.3))
for k, rho in enumerate(('0.35', '0.75', '2.0')):
    g = np.array(LS[rho]['g']); C = np.array(LS[rho]['chi2']); X, Y = np.meshgrid(g, g)
    cs = ax[k].contourf(X, Y, np.log10(C+1e-3), levels=np.linspace(-1, 6, 29), cmap='magma_r', extend='both')
    cl = ax[k].contour(X, Y, C, levels=[1, 9, 100], colors=['w', 'w', 'w'], linewidths=[1.6, 1.0, 0.7]); ax[k].clabel(cl, fmt={1: r'1$\sigma$', 9: r'3$\sigma$', 100: r'10$\sigma$'}, fontsize=7)
    L = g.max(); d = np.array([a, -m]); d = d/np.abs(d).max()*L
    ax[k].plot([-d[0], d[0]], [-d[1], d[1]], c=BLUE, ls='--', lw=1.4, label=r'predicted flat direction $a\,\mathbf{e}_{F_y}-m\,\mathbf{v}$ (Cor. 1)')
    ax[k].plot(0, 0, 'w*', ms=10, mec='k'); ax[k].set_xlabel(r'step along $\mathbf{e}_{F_y}$ (change of $\ln F_y$)'); (ax[k].set_ylabel(r'change of $\ln\kappa$ ($\sigma_b$ held fixed exactly)') if k == 0 else None)
    ax[k].set_title(r'(%s) $\rho=%s$, window $\pm%g$' % ('abc'[k], rho, L))
    if k == 0: ax[k].legend(fontsize=6.6, loc='upper right')
cb = f.colorbar(cs, ax=ax, fraction=0.02); cb.set_label(r'$\log_{10}\,\Delta\chi^2$ (noise-free cost, 5 sensors, 3% noise)')
f.savefig(OUT+'fig_landscape.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_landscape.png', bbox_inches='tight'); plt.close(f)
# ------------------------------------------------------------------ Fig. S: regime synthesis (tower)
TI = json.load(open('results_tower/tower_ident.json')); TB = json.load(open('results_theory/theoryB_tower.json')); LT = json.load(open('results_regime/lintest_tower.json'))
TC = json.load(open('results_theory/theoryC_tower.json')); O = json.load(open('results_tower/tower_o4_main.json')); RS = {(x['rho'], x['seed']): x for x in json.load(open('results_tower/tower_o4_restart.json'))}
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
for meth, c_, lab in (('oracle', '0.4', 'true law, $F_y$ fitted'), ('dahl', ORG, 'misspecified (Dahl)'), ('nn', GRN, 'neural closure (after restart)')):
    rr = sorted(set(q['rho'] for q in O)); mv = [np.median([RS.get((q['rho'], q['seed']), q)['heldout'] if meth == 'nn' else q['heldout'] for q in O if q['method'] == meth and q['rho'] == r]) for r in rr]
    ax[3].loglog(rr, mv, 'o-', c=c_, label=lab)
ax[3].axhline(0.03, c='k', ls=':', lw=0.8); ax[3].text(0.09, 0.034, 'noise level', fontsize=7); ax[3].set_ylabel('held-out relative error'); ax[3].set_xlabel(r'activation ratio $\rho$'); ax[3].set_title('(d) Can the joint law be learned?'); ax[3].legend(loc='upper left', fontsize=6.6)
bands(ax[4]); rr = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]; N = TC['2.0']['N']; cs_ = chi2.ppf(1-1e-3, N-1)/N
cm = [100*np.sqrt(np.expm1(min((N*(cs_-1)+1)/TC[str(r)]['trG'], 50))) for r in rr]
ax[4].loglog(rr, cm, 'o-', c=INK); ax[4].axhspan(10, 30, color=GRN, alpha=.08); ax[4].text(0.36, 13, 'typical bolt-preload scatter', fontsize=7)
ax[4].set_ylim(0.5, 300); ax[4].set_ylabel('smallest detectable COV [%]'); ax[4].set_xlabel(r'activation ratio $\rho$'); ax[4].set_title('(e) Can joint-to-joint scatter be seen?')
bands(ax[5]); import og_exp_tower as ex
from og_nn import params_from_theta, init_tangent, rayleigh, ALPHA
Mm = ex.M; fr, zt = [], []
for r in RH:
    th = np.array(np.median([q['theta'] for q in LT if q['law'] == 2.0 and q['rho'] == r], axis=0)); k1, k2, F1, x1 = params_from_theta(Mm, th)
    K = init_tangent(Mm['X'], Mm['conn'], Mm['dofmap'], Mm['L0'], k1, Mm['isj'], k2, F1, ALPHA, np.array([2.0]), Mm['ndof']); fr.append(rayleigh(K, Mm['M'], x1)[1][0]); zt.append(100*x1)
ax[5].plot(Rr, fr, 'o-', c=BLUE); a2 = ax[5].twinx(); a2.plot(Rr, zt, 's--', c=RED); ax[5].set_ylabel('equivalent first frequency [Hz]', color=BLUE); a2.set_ylabel('equivalent damping [%]', color=RED)
ax[5].set_xlabel(r'activation ratio $\rho$'); ax[5].set_title('(f) What a modal test would see')
plt.tight_layout(); f.savefig(OUT+'fig_synthesis.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_synthesis.png', bbox_inches='tight'); plt.close(f)
print('corr sF:', np.round(cF, 4)); print('corr sv:', np.round(cv, 4)); print('nF', np.round(nF, 3)); print('nv', np.round(nv, 3))
print('saved')
