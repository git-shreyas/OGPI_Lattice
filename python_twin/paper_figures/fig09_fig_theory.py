"""Figure 9 of the paper (fig_theory.pdf): numerical checks of the Fisher-information theory, panels (a)-(h).
Plot code from fig_theory.py at journal size (4 x 2 grid, about 468 pt wide); the legend of (a) is shared with (b) in a
row below them.
Inputs: results_theory/theoryB_{lattice,tower}.json, results_theory/theoryB_{lattice,tower}_eps1e-6.json,
results_regime/lintest_{lattice,tower}.json, results_theory/theoryC_tower.json, results_tower/tower_het.json;
og_tower.LEVELS (panel heights). Output: paper_figures/out/fig_theory.pdf.
Run from python_twin/:  python paper_figures/fig09_fig_theory.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from scipy.stats import chi2
_mt.SHRINK_FACTOR = 0.8
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.labelsize': 9,
                     'legend.handlelength': 1.6, 'legend.labelspacing': 0.25, 'legend.borderpad': 0.3, 'legend.handletextpad': 0.4, 'savefig.dpi': 300,
                     'axes.titlepad': 3.0, 'axes.labelpad': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'lines.linewidth': 1.3})
FW, FH = 6.35, 8.1
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); p = 3
COL = {2.0: '#1f5fa8', 4.0: '#7b2cbf', -1.0: '#e67e22'}; LB = {2.0: 'BW $m=2$', 4.0: 'BW $m=4$', -1.0: 'Dahl $m=1$'}; LS = {'lattice': '--', 'tower': '-'}
def cross(c, thr):
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]: return float(np.exp(np.log(RH[i])+(np.log(thr)-np.log(c[i]))*(np.log(RH[i+1])-np.log(RH[i]))/(np.log(c[i+1])-np.log(c[i]))))
def rho_at(sd, tau):
    ls = np.log(sd)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]: return float(np.exp(np.log(RH[i])+(np.log(tau)-ls[i])*(np.log(RH[i+1])-np.log(RH[i]))/(ls[i+1]-ls[i])))
f = plt.figure(figsize=(FW, FH), layout='constrained')
f.get_layout_engine().set(h_pad=0.02, w_pad=0.03, hspace=0.0, wspace=0.02)
gs = f.add_gridspec(5, 2, height_ratios=[0.94, 0.235, 0.94, 1.04, 1.12])
ax = [f.add_subplot(gs[r, c]) for r in (0, 2, 3, 4) for c in (0, 1)]
lax = f.add_subplot(gs[1, :]); lax.axis('off')
for st in ('lattice', 'tower'):
    T6 = json.load(open('results_theory/theoryB_%s_eps1e-6.json' % st)); T3 = json.load(open('results_theory/theoryB_%s.json' % st))
    L = json.load(open('results_regime/lintest_%s.json' % st))
    for law in (2.0, 4.0, -1.0):
        x = [q for q in T6 if q['law'] == law]; m = x[0]['m']; ok = RH <= 1.0
        if law == 4.0: ok = ok & (RH >= 0.2)
        ax[0].loglog(RH[ok], [1-q['ratio'] for q, o in zip(x, ok) if o], LS[st], marker='o', ms=2.8, c=COL[law], label='%s, %s' % (st, LB[law]))
        y = np.array([q['vv_ff']/(q['a']/m)**2 for q in x]); ok2 = (RH <= 1.0) & ((RH >= 0.35) if law == 4.0 else True)
        ax[1].semilogx(RH[ok2], y[ok2], LS[st], marker='o', ms=2.8, c=COL[law])
        x3 = [q for q in T3 if q['law'] == law]; N = x3[0]['N']
        pred = np.array([1+(q['lam']-p)/N for q in x3]); obs = np.array([np.median([y_['cost_floor'] for y_ in L if y_['law'] == law and y_['rho'] == r]) for r in RH])
        k = RH <= 1.5; ax[2].loglog(pred[k], obs[k], 'o' if st == 'tower' else 's', c=COL[law], ms=3.6, mfc='none' if st == 'lattice' else COL[law])
        sdk = np.array([q['I_k']**-0.5 for q in x3])
        for thr, mk in (('1.5', '^'), ('a', 'v')):
            c = 1.5 if thr == '1.5' else chi2.ppf(1-1e-3, N-p)/N; tau = 1/(m*np.sqrt(N*(c-1)+p)); r = rho_at(sdk, tau)
            if r: ax[3].plot(r, cross(obs, c), mk, c=COL[law], ms=5, mfc='none' if st == 'lattice' else COL[law])
xx = np.array([0.1, 0.6]); ax[0].loglog(xx, 0.0035*(xx/0.1)**2, 'k:', lw=0.9); ax[0].text(0.135, 0.0047, r'$\propto\rho^{2}$', fontsize=8.5, ha='left', va='top')
xx = np.array([0.2, 0.55]); ax[0].loglog(xx, 0.0009*(xx/0.2)**4, 'k:', lw=0.9); ax[0].text(0.575, 0.0009*(0.55/0.2)**4*0.85, r'$\propto\rho^{4}$', fontsize=8.5, va='top')
ax[0].set_xlabel(r'$\rho$'); ax[0].set_ylabel(r'$1-m^2\lambda/I_\kappa$'); ax[0].set_title(r'(a) Prop. 3: $m^2\lambda\to I_\kappa$, error $O(\rho^m)$'); ax[0].grid(alpha=.3, which='both'); ax[0].set_ylim(5e-4, 1)
h, l = ax[0].get_legend_handles_labels(); o = [0, 3, 1, 4, 2, 5]
lax.legend([h[i] for i in o], [l[i] for i in o], ncol=3, loc='center', frameon=False, columnspacing=1.6, borderaxespad=0.0, borderpad=0.0)
ax[1].axhline(1, c='k', lw=0.8); ax[1].set_ylim(0, 1.7); ax[1].set_xlabel(r'$\rho$'); ax[1].set_ylabel(r'$(F_{vv}/F_{FF})\,/\,(a/m)^2$'); ax[1].set_title(r'(b) Lemma 1: $\mathbf{s}_v\parallel\mathbf{s}_F$, ratio $\to(a/m)^2$'); ax[1].grid(alpha=.3, which='both')
lim = [0.9, 400]; ax[2].plot(lim, lim, 'k--', lw=0.8); ax[2].set_xlim(lim); ax[2].set_ylim(lim); ax[2].set_xlabel(r'predicted $1+(\lambda-p)/N_s$'); ax[2].set_ylabel(r'observed linear-fit cost $c_{\mathrm{lin}}$')
ax[2].set_title(r'(c) Linear-fit cost, $\rho\leq1.5$'); ax[2].grid(alpha=.3, which='both'); ax[2].plot([], [], 'ko', ms=3.6, label='tower'); ax[2].plot([], [], 'ks', ms=3.6, mfc='none', label='lattice'); ax[2].legend(loc='upper left')
lim = [0.08, 1.2]; ax[3].plot(lim, lim, 'k--', lw=0.8); ax[3].set_xscale('log'); ax[3].set_yscale('log'); ax[3].set_xlim(lim); ax[3].set_ylim(lim)
ax[3].plot([], [], 'k^', ms=5, label='threshold 1.5'); ax[3].plot([], [], 'kv', ms=5, label=r'threshold $\alpha=10^{-3}$'); ax[3].legend(loc='lower right', handlelength=1.0, borderaxespad=0.3)
ax[3].set_xlabel(r'predicted $\rho_F^{\kappa}(\tau^*)$'); ax[3].set_ylabel(r'observed $\rho_{\mathrm{lin}}$'); ax[3].set_title(r'(d) Cor. 2: detector boundary'); ax[3].grid(alpha=.3, which='both')
for law in (2.0, 4.0, -1.0): ax[1].plot([], [], c=COL[law], label=LB[law])
ax[1].legend(loc='lower left', borderaxespad=0.25)
# Proposition 4
C = json.load(open('results_theory/theoryC_tower.json')); het = json.load(open('results_tower/tower_het.json'))
cr = {0.75: '#8e44ad', 2.0: '#1f5fa8', 5.0: '#c0392b'}; mk = {0.1: 'o', 0.2: 's', 0.3: '^'}
for rho in (0.75, 2.0, 5.0):
    c = C[str(rho)]; qs = [x for x in het if x['rho'] == rho]
    for q, pr in zip(qs, c['pred']): ax[4].scatter(pr, q['lnFy_err'], marker=mk[q['cov']], c=cr[rho], s=13)
    ax[4].scatter([], [], c=cr[rho], s=22, label=r'$\rho=%g$ (corr. %.2f)' % (rho, np.corrcoef(c['pred'], c['obs'])[0, 1]))
lim = [-0.55, 0.25]; ax[4].plot(lim, lim, 'k--', lw=0.8); ax[4].set_xlim(lim); ax[4].set_ylim(lim); ax[4].set_xticks([-0.4, -0.2, 0.0]); ax[4].set_yticks([-0.4, -0.2, 0.0]); ax[4].legend(loc='lower right', handlelength=0.6, labelspacing=0.1, borderpad=0.2, handletextpad=0.3, borderaxespad=0.15)
ax[4].set_xlabel(r'predicted $\sum_e w_e\ln f_e$'); ax[4].set_ylabel(r'fitted $\ln\hat F_y-\ln F_y$ (45 fits)'); ax[4].set_title('(e) Prop. 4a: information-weighted average'); ax[4].grid(alpha=.3)
from og_tower import LEVELS
J = [e for e in range(48) if 16 <= e < 40]; pan = {l: [e for e in J if e in (24+2*l, 25+2*l, 16+l)] for l in range(8)}
yc = np.array([(LEVELS[l]+LEVELS[l+1])/2 for l in range(8)])
for k, rho in enumerate((0.75, 2.0, 5.0)):
    w = dict(zip(J, C[str(rho)]['w'])); wp = [sum(w[e] for e in pan[l]) for l in range(8)]
    ax[5].barh(yc+(k-1)*0.9, wp, height=0.9, color=cr[rho], label=r'$\rho=%g$' % rho)
ax[5].set_yticks(yc); ax[5].set_yticklabels(['%g–%g' % (LEVELS[l], LEVELS[l+1]) for l in range(8)], fontsize=8.5); ax[5].set_xlabel(r'weight of the panel, $\sum_{e\in g}w_e$')
ax[5].set_ylabel('bracing panel [m]'); ax[5].set_title('(f) Where the common $F_y$ comes from'); ax[5].legend(loc='lower right'); ax[5].grid(alpha=.3, axis='x')
rr = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]
for thr, ls in (('a', '-'), ('1.5', '--')):
    cm = []
    for r in rr:
        c = C[str(r)]; N = c['N']; cs = chi2.ppf(1-1e-3, N-1)/N if thr == 'a' else 1.5
        cm.append(np.sqrt(np.expm1(min((N*(cs-1)+1)/c['trG'], 50))))
    ax[6].loglog(rr, 100*np.array(cm), ls, marker='o', ms=3, c='k', label=r'threshold $\alpha=10^{-3}$' if thr == 'a' else 'threshold 1.5')
ax[6].axhspan(10, 30, color='#eaf3ea', zorder=0); ax[6].text(5.45, np.sqrt(10*30), 'COV range of the\nscatter study', fontsize=8.5, ha='right', va='center', linespacing=1.0)
ax[6].set_xticks([0.35, 0.5, 1, 2, 5]); ax[6].set_xticklabels(['0.35', '0.5', '1', '2', '5']); ax[6].minorticks_off()
ax[6].set_ylim(0.5, 300); ax[6].set_xlabel(r'$\rho$'); ax[6].set_ylabel('smallest detectable COV\nof $F_{y,e}$ [%]', linespacing=1.3); ax[6].set_title('(g) Prop. 4b: detectability of scatter'); ax[6].legend(loc='upper right', handlelength=1.3, borderaxespad=0.25, borderpad=0.25, labelspacing=0.2, handletextpad=0.3); ax[6].grid(alpha=.3, which='both')
for rho, c_ in cr.items():
    ax[7].semilogx(C[str(rho)]['sd_panel_T5'], yc, '-o', c=c_, ms=3, label=r'T5, $\rho=%g$' % rho)
    ax[7].semilogx(C[str(rho)]['sd_panel_Dopt'], yc, ':s', c=c_, ms=2.6, label=r'D-opt., $\rho=%g$' % rho)
ax[7].axvline(0.1, c='k', lw=0.8, ls='--'); ax[7].set_yticks(yc); ax[7].set_yticklabels(['%g–%g' % (LEVELS[l], LEVELS[l+1]) for l in range(8)], fontsize=8.5)
ax[7].set_xlabel(r'CRLB sd$(\ln F_{y,g})$, per panel'); ax[7].set_title('(h) Prop. 4c: slip load per panel'); ax[7].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.265), ncol=2, columnspacing=1.0, frameon=False); ax[7].grid(alpha=.3, which='both')
# One draw before saving: the constrained layout is then solved once more at savefig, which gives the installed layout.
f.canvas.draw()
f.savefig(OUT+'fig_theory.pdf', bbox_inches='tight'); print('saved fig_theory')
