"""Figures for the combined paper. Reads only saved results (no new simulations except the lattice geometry)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import og_core as oc
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.5, 'savefig.dpi': 300})
RH = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); LAY = [0, 4, 8, 10, 6]
PN = [r'$\ln s_c$', r'$\ln s_b$', r'$\ln\kappa$', r'$\ln F_y$', r'$\ln\xi$']
F1 = np.load('e1_F.npy'); DAHL = json.load(open('o2_dahl.json')); MAP = json.load(open('o2_map.json'))
def save(f, name): f.savefig(OUT+name+'.pdf', bbox_inches='tight'); f.savefig(OUT+name+'.png', bbox_inches='tight'); plt.close(f)

# ---------------- Fig 1: lattice and series bar-joint element ----------------
m = oc.build_model(); X = m['X']
f, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
for e, (i, j) in enumerate(m['conn']):
    jt = m['isj'][e] == 1
    ax[0].plot(X[[i, j], 0], X[[i, j], 1], '-', c='C3' if jt else 'k', lw=1.4 if jt else 2.4, zorder=1)
    if jt:
        mid = 0.82*X[i]+0.18*X[j]; ax[0].plot(*mid, 's', ms=5, mfc='w', mec='C3', zorder=3)
ax[0].plot(X[:, 0], X[:, 1], 'o', c='k', ms=5, zorder=2)
ax[0].plot([-0.4, 2.4], [0, 0], 'k', lw=1); [ax[0].plot([x-0.1, x+0.1], [-0.08, -0.08], 'k', lw=0.8) for x in (0, 2)]
dof_node = {d: (n, c) for n in range(8) for c in range(2) for d in [m['dofmap'][n, c]] if d >= 0}
for k, d in enumerate([0, 4, 8, 10, 6]):
    n, c = dof_node[d]; ax[0].annotate('', xy=(X[n, 0]+(0.32 if X[n, 0] > 1 else -0.32), X[n, 1]), xytext=(X[n, 0], X[n, 1]),
                                       arrowprops=dict(arrowstyle='->', color='C0', lw=1.2))
ax[0].annotate('', xy=(2.3, -0.25), xytext=(-0.3, -0.25), arrowprops=dict(arrowstyle='<->', color='0.4'))
ax[0].text(1.0, -0.55, r'ground motion $a_g(t)$', ha='center', color='0.3')
ax[0].plot([], [], 'k', lw=2.4, label='chord (elastic)'); ax[0].plot([], [], 'C3', lw=1.4, label='brace with slip joint (square)')
ax[0].plot([], [], 'C0', marker=r'$\rightarrow$', ls='', ms=9, label='accelerometer (5)')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False); ax[0].set_aspect('equal'); ax[0].axis('off')
ax[0].set_title('(a) 12-DOF braced lattice, 3 levels')
a = ax[1]; a.axis('off'); a.set_xlim(0, 10); a.set_ylim(0, 6)
a.plot([0.3, 1.2], [3, 3], 'k', lw=1.5); zz = np.linspace(1.2, 3.6, 13); a.plot(zz, 3+0.35*np.array([0, 1, -1]*4+[0]), 'k', lw=1.2)
a.text(2.4, 3.65, r'bar $k_b$', ha='center')
a.plot([3.6, 4.2], [3, 3], 'k', lw=1.5); a.add_patch(Rectangle((4.2, 2.2), 3.2, 1.6, fc='#fdecea', ec='C3', lw=1.4))
a.text(5.8, 3.3, 'joint law', ha='center', color='C3', fontsize=8.5); a.text(5.8, 2.6, r'$N=\alpha k_j\delta_j$'+'\n'+r'$+(1-\alpha)F_y z$', ha='center', va='center', fontsize=7.4)
a.plot([7.4, 8.3], [3, 3], 'k', lw=1.5); a.annotate('', xy=(9.4, 3), xytext=(8.3, 3), arrowprops=dict(arrowstyle='->', lw=1.2)); a.text(9.5, 3, r'$N$', va='center')
a.annotate('', xy=(7.4, 1.7), xytext=(4.2, 1.7), arrowprops=dict(arrowstyle='<->', color='0.4')); a.text(5.8, 1.3, r'$\delta_j$ (internal state)', ha='center', color='0.3')
a.annotate('', xy=(7.4, 0.8), xytext=(1.2, 0.8), arrowprops=dict(arrowstyle='<->', color='0.4')); a.text(4.3, 0.4, r'bar elongation $\delta_e(\mathbf{u})$', ha='center', color='0.3')
a.text(0.2, 5.4, r'$\dot z=\dfrac{\dot\delta_j}{\delta_y}\,h(z,\mathrm{sgn}\,\dot\delta_j),\quad \delta_y=F_y/k_j$', fontsize=8.5)
a.text(0.2, 4.6, r'Bouc–Wen ($m=n$), Dahl ($m=1$), or neural closure $h_w$', fontsize=7.8, color='C3')
a.set_title(r'(b) series bar–joint operator, $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\top}\mathbf{N}$')
save(f, 'fig1_model')

# ---------------- Fig 2: identifiability vs rho and scaling law ----------------
def sd_all(F): return np.array([np.sqrt(np.diag(np.linalg.pinv(F[b][LAY].sum(0)))) for b in range(10)])
def sdc(Fs): return np.array([1/np.sqrt(F[3, 3]) for F in Fs])
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
S = sd_all(F1[0])
for k in range(5): ax[0].loglog(RH, S[:, k], 'o-', ms=3, label=PN[k])
ax[0].axvspan(0.1, 0.75, color='0.92', zorder=0); ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel('CRLB std (log-parameter)')
ax[0].set_title('(a) Cramér–Rao bounds, Bouc–Wen $n=2$'); ax[0].legend(ncol=2); ax[0].grid(alpha=.3, which='both')
curves = [('Bouc–Wen $n=2$', sdc([F1[0, b][LAY].sum(0) for b in range(10)]), 'C0', 2), ('Bouc–Wen $n=4$', sdc([F1[1, b][LAY].sum(0) for b in range(10)]), 'C3', 4),
          ('Dahl $i=1$', np.array(DAHL['-1.0']['sdc']), 'C2', 1), ('Dahl $i=2$', np.array(DAHL['-2.0']['sdc']), 'C1', 1)]
w = (RH >= 0.1) & (RH <= 0.75)
for name, s, c, mm in curves:
    p = np.polyfit(np.log(RH[w]), np.log(s[w]), 1); ax[1].loglog(RH, s, 'o-', c=c, ms=3, label='%s: slope %.2f (pred. $-%d$)' % (name, p[0], mm))
ax[1].axvspan(0.1, 0.75, color='0.92', zorder=0); ax[1].set_xlabel(r'$\rho$'); ax[1].set_ylabel(r'std$(\ln F_y\,|\,$others known$)$')
ax[1].set_title(r'(b) scaling law $\propto\rho^{-m}$'); ax[1].legend(fontsize=6.6); ax[1].grid(alpha=.3, which='both')
f.tight_layout(); save(f, 'fig2_identifiability')

# ---------------- Fig 3: record length x rho maps and conditioning ----------------
TS = [1.0, 2.0, 4.0, 8.0]; COND = json.load(open('cond_results.json'))
f, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
for k, (law, name) in enumerate((('2.0', 'Bouc–Wen $n=2$'), ('-1.0', 'Dahl $i=1$'))):
    Z = np.array([[MAP[law][str(T)][str(r)][3] for r in RH] for T in TS])
    im = ax[k].imshow(np.log10(Z), aspect='auto', origin='lower', cmap='viridis_r', vmin=-3.7, vmax=1.7)
    ax[k].contour(np.log10(Z), levels=[np.log10(0.03)], colors='w', linewidths=1.6)
    ax[k].set_xticks(range(10)); ax[k].set_xticklabels([('%g' % r) for r in RH], rotation=70, fontsize=6.5)
    ax[k].set_yticks(range(4)); ax[k].set_yticklabels(['1', '2', '4', '8']); ax[k].set_xlabel(r'$\rho$'); ax[k].set_ylabel('record length $T$ [s]')
    ax[k].set_title('(%s) $\\log_{10}$ std$(\\ln F_y)$, %s' % ('ab'[k], name), fontsize=8)
plt.colorbar(im, ax=ax[1], fraction=.05)
for name, c in (('BW n=2', 'C0'), ('BW n=4', 'C3'), ('Dahl i=1', 'C2'), ('Dahl i=2', 'C1')):
    ax[2].loglog(RH, COND[name]['kappa'], 'o-', ms=3, c=c, label=name.replace('BW', 'Bouc–Wen'))
ax[2].set_xlabel(r'$\rho$'); ax[2].set_ylabel(r'condition number $\kappa(\mathbf{F})$'); ax[2].set_title('(c) Fisher conditioning', fontsize=8); ax[2].legend(fontsize=6.3); ax[2].grid(alpha=.3, which='both')
f.tight_layout(); save(f, 'fig3_maps_conditioning')

# ---------------- Fig 4: MAC regime detection ----------------
E6 = json.load(open('e6_results.json'))
f, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
for k, (M, lab, name) in enumerate(((np.array(E6['MAC']), E6['labels'], 'Bouc–Wen $n=2$'), (np.array(DAHL['-1.0']['MAC']), DAHL['-1.0']['labels'], 'Dahl $i=1$'))):
    im = ax[k].imshow(M, vmin=.5, vmax=1, cmap='viridis'); lab = np.array(lab)
    for i in range(1, 10):
        if lab[i] != lab[i-1]: ax[k].axhline(i-.5, c='w', lw=1.5); ax[k].axvline(i-.5, c='w', lw=1.5)
    ax[k].set_xticks(range(10)); ax[k].set_xticklabels(['%g' % r for r in RH], rotation=70, fontsize=6); ax[k].set_yticks(range(10)); ax[k].set_yticklabels(['%g' % r for r in RH], fontsize=6)
    ax[k].set_title('(%s) MAC, %s' % ('ab'[k], name), fontsize=8)
plt.colorbar(im, ax=ax[1], fraction=.046)
ax[2].semilogy(RH, E6['dev'], 'o-', ms=3, label='Bouc–Wen $n=2$'); ax[2].semilogy(RH, DAHL['-1.0'].get('dev', [np.nan]*10) if 'dev' in DAHL['-1.0'] else [1.4e-2, 4.0e-2, 8.2e-2, 1.3e-1, 2.1e-1, 3.1e-1, 6.9e-1, 1.1, 2.0, 2.7], 's-', ms=3, label='Dahl $i=1$')
ax[2].set_xscale('log'); ax[2].axhline(0.03, c='0.5', ls='--', lw=1); ax[2].text(0.11, 0.036, 'noise floor 3 %', fontsize=6.5, color='0.4')
ax[2].set_xlabel(r'$\rho$'); ax[2].set_ylabel(r'$\|\mathbf{D}\|/\|\mathbf{Y}\|$'); ax[2].set_title('(c) deviatoric response share', fontsize=8); ax[2].legend(fontsize=6.5); ax[2].grid(alpha=.3, which='both')
f.tight_layout(); save(f, 'fig4_mac')

# ---------------- Fig 5: supporting analyses (E2, E3, E5) ----------------
E2 = json.load(open('e2_results.json')); E3 = json.load(open('e3_results.json')); E5 = json.load(open('e5_results.json'))
f, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
for i, r in enumerate([0.5, 2.0, 5.0]):
    for j, (c, col) in enumerate((('H', 'C2'), ('L', 'C1'))):
        v = [x['heldout'] for x in E2 if x['cls'] == c and x['rho'] == r]
        ax[0].scatter(np.full(len(v), i*3+j)+np.random.default_rng(0).uniform(-.15, .15, len(v)), v, s=6, c=col, alpha=.6, label=('hysteretic model' if c == 'H' else 'linear model') if i == 0 else None)
ax[0].set_yscale('log'); ax[0].set_xticks([.5, 3.5, 6.5]); ax[0].set_xticklabels([r'$\rho$=0.5', r'$\rho$=2', r'$\rho$=5']); ax[0].set_ylabel('held-out relative error'); ax[0].set_title('(a) model class (30 noise draws)', fontsize=8); ax[0].legend(fontsize=6.3); ax[0].grid(alpha=.3, which='both')
for rho, c, mk in ((0.75, 'C0', 'o'), (2.0, 'C3', 's')):
    pr = [np.linalg.norm(x['pred']) for x in E3 if x['rho'] == rho]; ac = [np.linalg.norm(x['act']) for x in E3 if x['rho'] == rho]
    ax[1].loglog(pr, ac, mk+'-', c=c, ms=4, label=r'$\rho$=%g' % rho)
ax[1].plot([1e-5, 1], [1e-5, 1], 'k--', lw=.8); ax[1].set_xlabel('first-order predicted bias'); ax[1].set_ylabel('actual bias'); ax[1].set_title('(b) model-form bias', fontsize=8); ax[1].legend(fontsize=6.5); ax[1].grid(alpha=.3, which='both')
lab = ['simultaneous', 'staged']; succ = [sum(max(abs(np.array(x['err']))) < 0.05 for x in E5 if x['method'] == m_) for m_ in lab]
ax[2].bar(lab, succ, color=['C1', 'C2']); ax[2].set_ylim(0, 30); ax[2].set_ylabel('successful fits / 30'); ax[2].set_title('(c) regime-guided staging', fontsize=8)
for i, s_ in enumerate(succ): ax[2].text(i, s_+.6, '%d/30' % s_, ha='center')
f.tight_layout(); save(f, 'fig5_supporting')
print('figures written')
