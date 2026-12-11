"""Additional paper figures: hysteresis loops, held-out time histories, Monte Carlo vs CRLB, method schematic."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
import og_exp_nn as ex
from og_nn import *
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f)
M_ = ex._M; ND = M_['ndof']; DT = 0.000625; T = 4.0; ALL = np.arange(ND)
O4 = json.load(open('o4_main.json')); PINN = json.load(open('pinn2_causal100_s0.json'))[0]
def p_of(rec):
    th = THETA_NOM.copy(); th[3] = THETA_NOM[3]+rec['lnFy_err']; return th
def law_of(rec):
    m = rec['method']
    return np.array([2.0]) if m == 'oracle' else (np.array([-1.0]) if m == 'dahl' else np.r_[0.0, rec['w']])
def pick(method, rho, seed=0): return [x for x in O4 if x['method'] == method and x['rho'] == rho and x['seed'] == seed][0]

# ---------- joint history by reconstructing the Newmark trajectory from accelerations ----------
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

f, ax = plt.subplots(1, 4, figsize=(7.6, 2.3))
Fy0 = np.exp(THETA_NOM[3])
for k, rho in enumerate((0.5, 2.0, 5.0)):
    for law, lab, c in ((np.array([2.0]), 'Bouc–Wen $n=2$', 'C0'), (np.array([-1.0]), 'Dahl $i=1$', 'C1')):
        el, e = joint_history(THETA_NOM, law, ex.amplitude(rho))
        N, D, dy = drive_joint(el, e, THETA_NOM, law)
        ax[k].plot(D/dy, N/Fy0, c=c, lw=0.6, label=lab)
    ax[k].set_title(r'$\rho=%g$' % rho); ax[k].set_xlabel(r'$\delta_j/\delta_y$'); ax[k].grid(alpha=.3)
ax[0].set_ylabel(r'$N/F_y$'); ax[0].legend(fontsize=6.5, loc='upper left')
el, e = joint_history(THETA_NOM, np.array([2.0]), ex.amplitude(2.0))
for rec, lab, c, ls in ((None, 'truth (Bouc–Wen)', 'k', '-'), (pick('nn', 2.0), 'neural closure', 'C0', '--'),
                        (pick('dahl', 2.0), 'misspecified (Dahl)', 'C1', '-'), (PINN, 'soft PINN (causal + L-BFGS)', 'C3', '-')):
    th = THETA_NOM if rec is None else p_of(rec); law = np.array([2.0]) if rec is None else (law_of(rec) if 'method' in rec and rec['method'] in ('oracle', 'dahl', 'nn') else np.r_[0.0, rec['w']])
    N, D, dy = drive_joint(el, e, th, law)
    ax[3].plot(el/(Fy0/(4*params_from_theta(M_, THETA_NOM)[0][e])), N/Fy0, c=c, ls=ls, lw=0.7 if c != 'C3' else 1.0, label=lab)
ax[3].set_title(r'same input, $\rho=2$'); ax[3].set_xlabel(r'bar elongation $/\delta_y$'); ax[3].legend(fontsize=5.2, loc='lower right'); ax[3].grid(alpha=.3)
f.tight_layout(); save(f, 'fig_loops')
print('loops done', flush=True)

# ---------- held-out time histories at rho = 2 ----------
rho = 2.0; off = 0.37; Ah = ex.amplitude(rho, off); Yt = ex.truth_data(THETA_NOM, Ah, off=off); ch = 8; tt = np.arange(Yt.shape[1])/200.0
preds = [('oracle', pick('oracle', rho), 'C2'), ('neural closure', pick('nn', rho), 'C0'), ('misspecified (Dahl)', pick('dahl', rho), 'C1'), ('soft PINN', PINN, 'C3')]
Yp = {}
for lab, rec, c in preds:
    law = law_of(rec) if rec.get('method') in ('oracle', 'dahl', 'nn') else np.r_[0.0, rec['w']]
    Yp[lab] = ex.model_output(p_of(rec), Ah, ALL, off=off, nbw=law)
f, ax = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True)
w = (tt >= 1.0) & (tt <= 3.0)
ax[0].plot(tt[w], Yt[ch, w], 'k', lw=1.6, label='truth'); ax[0].plot(tt[w], Yp['neural closure'][ch, w], 'C0--', lw=1, label='neural closure'); ax[0].plot(tt[w], Yp['oracle'][ch, w], 'C2:', lw=1, label='oracle')
ax[1].plot(tt[w], Yt[ch, w], 'k', lw=1.6, label='truth'); ax[1].plot(tt[w], Yp['misspecified (Dahl)'][ch, w], 'C1', lw=1, label='misspecified (Dahl)'); ax[1].plot(tt[w], Yp['soft PINN'][ch, w], 'C3', lw=1, label='soft PINN (causal + L-BFGS)')
for lab, rec, c in preds:
    ax[2].semilogy(tt[w], np.abs(Yp[lab][ch, w]-Yt[ch, w])+1e-6, c=c, lw=0.8, label='%s (rel. error %.1e)' % (lab, np.linalg.norm(Yp[lab]-Yt)/np.linalg.norm(Yt)))
for a_, tl in zip(ax, ('(a) operator-guided closure and oracle', '(b) misspecified law and soft-penalty PINN', '(c) absolute error')):
    a_.set_title(tl, loc='left', fontsize=8.5); a_.grid(alpha=.3); a_.legend(fontsize=6.6, ncol=3 if a_ is not ax[2] else 2, loc='upper right')
ax[0].set_ylabel(r'acc. [m/s$^2$]'); ax[1].set_ylabel(r'acc. [m/s$^2$]'); ax[2].set_ylabel(r'$|\Delta a|$ [m/s$^2$]'); ax[2].set_xlabel('time [s] (held-out record, level-3 sensor)')
f.tight_layout(); save(f, 'fig_timehist')
print('timehist done', flush=True)

# ---------- Monte Carlo vs CRLB ----------
E2 = json.load(open('e2_results.json')); F1 = np.load('e1_F.npy'); LAY = [0, 4, 8, 10, 6]
Fs = {0.5: F1[0, 3][LAY].sum(0), 2.0: F1[0, 7][LAY].sum(0), 5.0: np.load('fim_rho5.npy')}
floor = 0.5*5*801; PN = [r'$\ln s_c$', r'$\ln s_b$', r'$\ln\kappa$', r'$\ln F_y$', r'$\ln\xi$']
f, ax = plt.subplots(1, 4, figsize=(7.6, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.4]))
for k, r in enumerate((0.5, 2.0, 5.0)):
    R = [x for x in E2 if x['cls'] == 'H' and x['rho'] == r]; ok = np.array([x['cost'] < 1.5*floor for x in R])
    sc = 1.0 if r < 1 else 1e3
    Th = (np.array([x['theta'] for x in R])-THETA_NOM)*sc; C = np.linalg.pinv(Fs[r])[np.ix_([1, 2], [1, 2])]*sc**2
    ax[k].scatter(Th[ok, 1], Th[ok, 2], s=7, c='C0', label='converged fits'); ax[k].scatter(Th[~ok, 1], Th[~ok, 2], s=12, marker='x', c='C3', label='failed fits')
    ev, V = np.linalg.eigh(C); ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax[k].add_patch(Ellipse((0, 0), 2*np.sqrt(5.991*ev[1]), 2*np.sqrt(5.991*ev[0]), angle=ang, fill=False, ec='k', lw=1.1, label='95% CRLB'))
    lim = 4*np.sqrt(np.diag(C)).max(); ax[k].set_xlim(-lim, lim); ax[k].set_ylim(-lim, lim)
    ax[k].set_title(r'$\rho=%g$ (%d/30 converged)' % (r, ok.sum()), fontsize=7.8); ax[k].set_xlabel(r'error $\ln s_b$' + ('' if sc == 1 else r' [$\times10^{-3}$]'), fontsize=7.5); ax[k].grid(alpha=.3)
    if sc != 1: ax[k].set_ylabel(r'[$\times10^{-3}$]', fontsize=7)
ax[0].set_ylabel(r'error $\ln\kappa$'); ax[0].legend(fontsize=5.6, loc='upper right')
for i, r in enumerate((0.5, 2.0, 5.0)):
    R = [x for x in E2 if x['cls'] == 'H' and x['rho'] == r and x['cost'] < 1.5*floor]; Th = np.array([x['theta'] for x in R])-THETA_NOM
    ratio = Th.std(0, ddof=1)/np.sqrt(np.diag(np.linalg.pinv(Fs[r])))
    ax[3].plot(range(5), ratio, 'o-', label=r'$\rho=%g$' % r)
ax[3].axhline(1, c='k', lw=.8); ax[3].set_yscale('log'); ax[3].set_xticks(range(5)); ax[3].set_xticklabels(PN, fontsize=7)
ax[3].set_ylabel('empirical std / CRLB'); ax[3].set_title('estimator efficiency', fontsize=7.8); ax[3].legend(fontsize=6.3); ax[3].grid(alpha=.3, which='both')
f.tight_layout(); save(f, 'fig_mc_crlb')
print('mc done', flush=True)

# ---------- method schematic ----------
f, a = plt.subplots(figsize=(7.4, 4.0)); a.axis('off'); a.set_xlim(0, 20); a.set_ylim(0, 11)
def box(x, y, w, h, txt, fc, ec='0.3', fs=7.6):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12', fc=fc, ec=ec, lw=1)); a.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, c='0.3'): a.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=c, lw=1.1))
a.text(4.9, 10.5, 'Operator-guided closure (this work)', ha='center', fontsize=9, weight='bold', color='C0')
a.text(15.1, 10.5, 'Soft-penalty PINN (baseline)', ha='center', fontsize=9, weight='bold', color='C3')
box(0.6, 8.3, 8.6, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights $\mathbf{w}$', '#e8f1fa')
box(0.6, 5.2, 8.6, 2.5, 'exact operator at every evaluation:\nNewmark + Newton on equations of motion\n'+r'assembly $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\top}\mathbf{N}$, joint solve with $h_{\mathbf{w}}(z,s)$'+'\n(equations satisfied exactly)', '#e8f1fa')
box(0.6, 2.9, 8.6, 1.6, 'simulated accelerations → same filter\n'+r'output error vs. 5 measured channels', '#e8f1fa')
box(0.6, 0.6, 8.6, 1.5, 'Levenberg–Marquardt, ≤40 iterations\n(26 unknowns, ~1 min)', '#e8f1fa')
arr(4.9, 8.3, 4.9, 7.75); arr(4.9, 5.2, 4.9, 4.55); arr(4.9, 2.9, 4.9, 2.15)
box(10.8, 8.3, 8.6, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights'+'\n'+r'+ network weights $\phi$', '#fbeaea')
box(10.8, 5.2, 8.6, 2.5, r'network $t\mapsto(\mathbf{u},\boldsymbol{\delta}_j,\mathbf{z})$'+'\nautodiff derivatives at collocation points\npenalties: EOM, force balance, rate law\n(equations only penalised)', '#fbeaea')
box(10.8, 2.9, 8.6, 1.6, 'data misfit on filtered network\naccelerations (same 5 channels)', '#fbeaea')
box(10.8, 0.6, 8.6, 1.5, 'Adam (20 000) ± causal weights + L-BFGS\n(~10 min); learned $(F_y,\\mathbf{w})$ re-simulated', '#fbeaea')
arr(15.1, 8.3, 15.1, 7.75, 'C3'); arr(15.1, 5.2, 15.1, 4.55, 'C3'); arr(15.1, 2.9, 15.1, 2.15, 'C3')
a.text(4.9, -0.35, r'$\rho=2$: held-out error $3.0\times10^{-3}$, $F_y$ recovered', ha='center', fontsize=7.6, color='C0')
a.text(15.1, -0.35, r'$\rho=2$: held-out error 0.6–1.0, $F_y$ inflated 30–90$\times$', ha='center', fontsize=7.6, color='C3')
save(f, 'fig_schematic')
print('schematic done', flush=True)
