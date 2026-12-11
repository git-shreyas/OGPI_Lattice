"""Figure: numerical verification of Lemma 1 and Propositions 3-4."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.2, 'legend.fontsize': 6.8, 'savefig.dpi': 300})
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); p = 3
COL = {2.0: '#1f5fa8', 4.0: '#7b2cbf', -1.0: '#e67e22'}; LB = {2.0: 'BW $m=2$', 4.0: 'BW $m=4$', -1.0: 'Dahl $m=1$'}; LS = {'lattice': '--', 'tower': '-'}
def cross(c, thr):
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]: return float(np.exp(np.log(RH[i])+(np.log(thr)-np.log(c[i]))*(np.log(RH[i+1])-np.log(RH[i]))/(np.log(c[i+1])-np.log(c[i]))))
def rho_at(sd, tau):
    ls = np.log(sd)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]: return float(np.exp(np.log(RH[i])+(np.log(tau)-ls[i])*(np.log(RH[i+1])-np.log(RH[i]))/(ls[i+1]-ls[i])))
f, ax = plt.subplots(2, 4, figsize=(15.5, 7.4)); ax = ax.ravel()
for st in ('lattice', 'tower'):
    T6 = json.load(open('results_theory/theoryB_%s_eps1e-6.json' % st)); T3 = json.load(open('results_theory/theoryB_%s.json' % st))
    L = json.load(open('results_regime/lintest_%s.json' % st))
    for law in (2.0, 4.0, -1.0):
        x = [q for q in T6 if q['law'] == law]; m = x[0]['m']; ok = RH <= 1.0
        if law == 4.0: ok = ok & (RH >= 0.2)
        ax[0].loglog(RH[ok], [1-q['ratio'] for q, o in zip(x, ok) if o], LS[st], marker='o', ms=3, c=COL[law], label='%s, %s' % (st, LB[law]))
        y = np.array([q['vv_ff']/(q['a']/m)**2 for q in x]); ok2 = (RH <= 1.0) & ((RH >= 0.35) if law == 4.0 else True)
        ax[1].semilogx(RH[ok2], y[ok2], LS[st], marker='o', ms=3, c=COL[law])
        x3 = [q for q in T3 if q['law'] == law]; N = x3[0]['N']
        pred = np.array([1+(q['lam']-p)/N for q in x3]); obs = np.array([np.median([y_['cost_floor'] for y_ in L if y_['law'] == law and y_['rho'] == r]) for r in RH])
        k = RH <= 1.5; ax[2].loglog(pred[k], obs[k], 'o' if st == 'tower' else 's', c=COL[law], ms=4, mfc='none' if st == 'lattice' else COL[law])
        sdk = np.array([q['I_k']**-0.5 for q in x3])
        for thr, mk in (('1.5', '^'), ('a', 'v')):
            c = 1.5 if thr == '1.5' else chi2.ppf(1-1e-3, N-p)/N; tau = 1/(m*np.sqrt(N*(c-1)+p)); r = rho_at(sdk, tau)
            if r: ax[3].plot(r, cross(obs, c), mk, c=COL[law], ms=6, mfc='none' if st == 'lattice' else COL[law])
xx = np.array([0.1, 0.6]); ax[0].loglog(xx, 0.0035*(xx/0.1)**2, 'k:', lw=0.9); ax[0].text(0.62, 0.0035*36, r'$\propto\rho^{2}$', fontsize=7.5)
xx = np.array([0.2, 0.55]); ax[0].loglog(xx, 0.0009*(xx/0.2)**4, 'k:', lw=0.9); ax[0].text(0.57, 0.0009*(0.55/0.2)**4*0.7, r'$\propto\rho^{4}$', fontsize=7.5)
ax[0].set_xlabel(r'$\rho$'); ax[0].set_ylabel(r'$1-m^2\lambda/I_\kappa$'); ax[0].set_title(r'(a) Prop. 3: $m^2\lambda\to I_\kappa$, error $O(\rho^m)$'); ax[0].legend(fontsize=5.8, ncol=1); ax[0].grid(alpha=.3, which='both'); ax[0].set_ylim(5e-4, 1)
ax[1].axhline(1, c='k', lw=0.8); ax[1].set_ylim(0, 1.7); ax[1].set_xlabel(r'$\rho$'); ax[1].set_ylabel(r'$(F_{vv}/F_{FF})\,/\,(a/m)^2$'); ax[1].set_title(r'(b) Lemma 1: $\mathbf{s}_v\parallel\mathbf{s}_F$, ratio $\to(a/m)^2$'); ax[1].grid(alpha=.3, which='both')
lim = [0.9, 400]; ax[2].plot(lim, lim, 'k--', lw=0.8); ax[2].set_xlim(lim); ax[2].set_ylim(lim); ax[2].set_xlabel(r'predicted $1+(\lambda-p)/N_s$'); ax[2].set_ylabel(r'observed linear-fit cost $c_{\mathrm{lin}}$')
ax[2].set_title(r'(c) Linear-fit cost, $\rho\leq1.5$'); ax[2].grid(alpha=.3, which='both'); ax[2].plot([], [], 'ko', ms=4, label='tower'); ax[2].plot([], [], 'ks', ms=4, mfc='none', label='lattice'); ax[2].legend(loc='upper left')
lim = [0.08, 1.2]; ax[3].plot(lim, lim, 'k--', lw=0.8); ax[3].set_xscale('log'); ax[3].set_yscale('log'); ax[3].set_xlim(lim); ax[3].set_ylim(lim)
ax[3].plot([], [], 'k^', label='threshold 1.5'); ax[3].plot([], [], 'kv', label=r'threshold $\alpha=10^{-3}$'); ax[3].legend(loc='upper left')
ax[3].set_xlabel(r'predicted $\rho_F^{\kappa}(\tau^*)$'); ax[3].set_ylabel(r'observed $\rho_{\mathrm{lin}}$'); ax[3].set_title(r'(d) Cor. 2: detector boundary'); ax[3].grid(alpha=.3, which='both')
for law in (2.0, 4.0, -1.0): ax[1].plot([], [], c=COL[law], label=LB[law])
ax[1].legend(loc='lower left')
# Proposition 4
C = json.load(open('results_theory/theoryC_tower.json')); het = json.load(open('results_tower/tower_het.json'))
cr = {0.75: '#8e44ad', 2.0: '#1f5fa8', 5.0: '#c0392b'}; mk = {0.1: 'o', 0.2: 's', 0.3: '^'}
for rho in (0.75, 2.0, 5.0):
    c = C[str(rho)]; qs = [x for x in het if x['rho'] == rho]
    for q, pr in zip(qs, c['pred']): ax[4].scatter(pr, q['lnFy_err'], marker=mk[q['cov']], c=cr[rho], s=18)
    ax[4].scatter([], [], c=cr[rho], label=r'$\rho=%g$ (corr. %.2f)' % (rho, np.corrcoef(c['pred'], c['obs'])[0, 1]))
lim = [-0.55, 0.15]; ax[4].plot(lim, lim, 'k--', lw=0.8); ax[4].set_xlim(lim); ax[4].set_ylim(lim); ax[4].legend(loc='upper left')
ax[4].set_xlabel(r'predicted $\sum_e w_e\ln f_e$'); ax[4].set_ylabel(r'fitted $\ln\hat F_y-\ln F_y$ (45 fits)'); ax[4].set_title('(e) Prop. 4a: information-weighted average'); ax[4].grid(alpha=.3)
from og_tower import LEVELS
J = [e for e in range(48) if 16 <= e < 40]; pan = {l: [e for e in J if e in (24+2*l, 25+2*l, 16+l)] for l in range(8)}
yc = np.array([(LEVELS[l]+LEVELS[l+1])/2 for l in range(8)])
for k, rho in enumerate((0.75, 2.0, 5.0)):
    w = dict(zip(J, C[str(rho)]['w'])); wp = [sum(w[e] for e in pan[l]) for l in range(8)]
    ax[5].barh(yc+(k-1)*0.9, wp, height=0.9, color=cr[rho], label=r'$\rho=%g$' % rho)
ax[5].set_yticks(yc); ax[5].set_yticklabels(['%g–%g' % (LEVELS[l], LEVELS[l+1]) for l in range(8)], fontsize=7); ax[5].set_xlabel(r'weight of the panel, $\sum_{e\in g}w_e$')
ax[5].set_ylabel('bracing panel [m]'); ax[5].set_title('(f) Where the common $F_y$ comes from'); ax[5].legend(loc='lower right'); ax[5].grid(alpha=.3, axis='x')
rr = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]
for thr, ls in (('a', '-'), ('1.5', '--')):
    cm = []
    for r in rr:
        c = C[str(r)]; N = c['N']; cs = chi2.ppf(1-1e-3, N-1)/N if thr == 'a' else 1.5
        cm.append(np.sqrt(np.expm1(min((N*(cs-1)+1)/c['trG'], 50))))
    ax[6].loglog(rr, 100*np.array(cm), ls, marker='o', ms=3.5, c='k', label=r'threshold $\alpha=10^{-3}$' if thr == 'a' else 'threshold 1.5')
ax[6].axhspan(10, 30, color='#eaf3ea', zorder=0); ax[6].text(0.37, 12, 'COV range of the scatter study', fontsize=7)
ax[6].set_xticks([0.35, 0.5, 1, 2, 5]); ax[6].set_xticklabels(['0.35', '0.5', '1', '2', '5']); ax[6].minorticks_off()
ax[6].set_ylim(0.5, 300); ax[6].set_xlabel(r'$\rho$'); ax[6].set_ylabel('smallest detectable COV of $F_{y,e}$ [%]'); ax[6].set_title('(g) Prop. 4b: detectability of scatter'); ax[6].legend(); ax[6].grid(alpha=.3, which='both')
for rho, c_ in cr.items():
    ax[7].semilogx(C[str(rho)]['sd_panel_T5'], yc, '-o', c=c_, ms=3.5, label=r'T5, $\rho=%g$' % rho)
    ax[7].semilogx(C[str(rho)]['sd_panel_Dopt'], yc, ':s', c=c_, ms=3, label=r'D-opt., $\rho=%g$' % rho)
ax[7].axvline(0.1, c='k', lw=0.8, ls='--'); ax[7].set_yticks(yc); ax[7].set_yticklabels(['%g–%g' % (LEVELS[l], LEVELS[l+1]) for l in range(8)], fontsize=7)
ax[7].set_xlabel(r'CRLB sd$(\ln F_{y,g})$, per panel'); ax[7].set_title('(h) Prop. 4c: slip load per panel'); ax[7].legend(fontsize=5.8, loc='upper right'); ax[7].grid(alpha=.3, which='both')
plt.tight_layout(); f.savefig(OUT+'fig_theory.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_theory.png', bbox_inches='tight'); print('saved')
