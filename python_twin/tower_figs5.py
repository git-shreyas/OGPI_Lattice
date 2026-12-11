"""Tower information and learning figure: per-channel slip-load information drawn on the tower, identifiability map
over activation ratio and record length, learned rate factor, and a held-out record."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import og_exp_tower as ex
from og_nn import *
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
M = ex.M; X = M['X']; RH = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; F = np.load('tower_F.npy')[0]
INK, RED, BLUE, GRN, ORG = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22'
f = plt.figure(figsize=(14.5, 8.4)); gs = f.add_gridspec(2, 4, hspace=0.36, wspace=0.5, width_ratios=[0.8, 0.8, 1.1, 1.1], height_ratios=[1.25, 1])
# (a,b) information per channel
for q, rho in enumerate((0.75, 2.0)):
    ax = f.add_subplot(gs[0, q]); Fr = F[RH.index(rho)]; info = np.array([Fr[i][3, 3] for i in range(M['ndof'])]); L = np.sqrt(info/info.max())*4.0
    ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.75', linewidths=0.9))
    for n in range(2, X.shape[0]):
        for c in (0, 1):
            d = M['dofmap'][n, c]; dx, dy_ = (L[d], 0) if c == 0 else (0, L[d])
            if L[d] > 0.05: ax.annotate('', xy=(X[n, 0]+dx, X[n, 1]+dy_), xytext=(X[n, 0], X[n, 1]), arrowprops=dict(arrowstyle='-|>', color=BLUE if c == 0 else RED, lw=1.6, mutation_scale=9))
    ax.plot([-4, 4], [0, 0], c=INK, lw=1); ax.set_xlim(-5.0, 9.0); ax.set_ylim(-1, 32); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(%s) information on $\\ln F_y$\nper channel, $\\rho=%g$' % ('ab'[q], rho), fontsize=8.8)
f.text(0.03, 0.47, 'arrow length $\\propto\\sqrt{F_{i,44}}$; blue: horizontal, red: vertical channel', fontsize=7.2, color='0.3')
# (c) record-length map
TT = json.load(open('tower_T.json')); ax = f.add_subplot(gs[0, 2]); Ts = TT['T']
Z = np.array([[s[3] for s in TT['sd'][str(T)]] for T in Ts]); Rg, Tg = np.meshgrid(RH, Ts)
cs = ax.contourf(Rg, Tg, np.log10(Z), levels=np.arange(-4, 2.01, 0.5), cmap='viridis_r'); cb = f.colorbar(cs, ax=ax); cb.set_label(r'$\log_{10}$ sd$(\ln F_y)$, T5, 3% noise', fontsize=7.5)
cl = ax.contour(Rg, Tg, np.log10(Z), levels=[-2, np.log10(0.03), -1], colors='w', linewidths=1.2); ax.clabel(cl, fmt={-2: '0.01', np.log10(0.03): '0.03', -1: '0.1'}, fontsize=7)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_yticks(Ts); ax.set_yticklabels(['%g' % t for t in Ts]); ax.minorticks_off()
ax.set_xticks([0.1, 0.35, 1, 2, 8]); ax.set_xticklabels(['0.1', '0.35', '1', '2', '8']); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel('record length T [s]'); ax.set_title('(c) Identifiability vs record length')
# (d) learned rate factor
O = json.load(open('tower_o4_main.json')); RS = {(x['rho'], x['seed']): x for x in json.load(open('tower_o4_restart.json'))}
ax = f.add_subplot(gs[0, 3]); z = np.linspace(-0.98, 0.98, 241)
def hcurve(P, s): return np.array([hlaw(float(s), zz, 1.0, P)[0] for zz in z])
for s, ls in ((1, '-'), (-1, '--')):
    ax.plot(z, hcurve(np.array([2.0]), s), c='k', lw=2.4, ls=ls, alpha=.35, label='true Bouc–Wen' if s == 1 else None)
    ax.plot(z, hcurve(np.array([-1.0]), s), c=ORG, lw=1.0, ls=ls, label='Dahl (start)' if s == 1 else None)
    for rho, c in ((2.0, GRN), (5.0, BLUE)):
        for x in [RS.get((y['rho'], y['seed']), y) for y in O if y['method'] == 'nn' and y['rho'] == rho]:
            ax.plot(z, hcurve(np.r_[0.0, x['w']], s), c=c, lw=0.9, ls=ls, alpha=.8, label=(r'closure, $\rho=%g$' % rho) if (s == 1 and x['seed'] == 0) else None)
ax.set_xlabel(r'hysteretic variable $z$'); ax.set_ylabel(r'rate factor $h(z,s)$'); ax.set_ylim(-0.05, 2.1); ax.set_title('(d) Learned joint law on the tower\n(solid: loading, dashed: unloading)', fontsize=9)
ax.legend(fontsize=6.8, loc='upper center'); ax.grid(alpha=.3)
# (e,f) held-out record
OFF = 0.37; rho = 2.0; Ah = ex.amplitude(rho, OFF); ch = ex.LAY_T5[-1]
Yt = ex.truth_data(THETA_NOM, Ah, off=OFF, nbw=np.array([2.0]))
def th_of(e): t = THETA_NOM.copy(); t[3] += e; return t
nn = RS.get((2.0, 0), [x for x in O if x['method'] == 'nn' and x['rho'] == 2.0 and x['seed'] == 0][0])
dh = [x for x in O if x['method'] == 'dahl' and x['rho'] == 2.0 and x['seed'] == 0][0]
lt = [x for x in json.load(open('lintest_tower.json')) if x['law'] == 2.0 and x['rho'] == 2.0 and x['seed'] == 0][0]
models = [('neural closure', ex.model_output(th_of(nn['lnFy_err']), Ah, ex.ALL, off=OFF, nbw=np.r_[0.0, nn['w']]), GRN),
          ('misspecified (Dahl)', ex.model_output(th_of(dh['lnFy_err']), Ah, ex.ALL, off=OFF, nbw=np.array([-1.0])), ORG),
          ('best linear model', ex.model_output(np.array(lt['theta']), Ah, ex.ALL, off=OFF, nbw=np.array([2.0])), '0.5')]
t = np.arange(Yt.shape[1])/ex.CFG['fs']; w = (t > 1.6) & (t < 4.6)
ax = f.add_subplot(gs[1, 0:2]); ax.plot(t[w], Yt[ch, w], c='k', lw=2.2, alpha=.35, label='truth')
for lab, Yp, c in models: ax.plot(t[w], Yp[ch, w], c=c, lw=0.9, label='%s (rel. error %.1e)' % (lab, np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
ax.set_xlabel('time [s]'); ax.set_ylabel(r'acceleration at 30 m [m/s$^2$]'); ax.set_title(r'(e) Held-out record, $\rho=2$ (top sensor of T5)'); ax.set_ylim(-7, 8); ax.legend(fontsize=6.4, loc='upper right', ncol=2); ax.grid(alpha=.3)
ax = f.add_subplot(gs[1, 2:4])
for lab, Yp, c in models: ax.semilogy(t[w], np.abs(Yp[ch, w]-Yt[ch, w])+1e-6, c=c, lw=0.8, label=lab)
ax.axhline(0.03*np.sqrt(np.mean(Yt**2)), c='k', ls=':', lw=1, label='noise level (3% rms)')
ax.set_xlabel('time [s]'); ax.set_ylabel(r'|error| [m/s$^2$]'); ax.set_ylim(1e-4, 10); ax.set_title('(f) Error on the held-out record'); ax.legend(fontsize=6.8, ncol=2, loc='upper right'); ax.grid(alpha=.3, which='both')
f.savefig(OUT+'fig_tower_info.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_tower_info.png', bbox_inches='tight')
for lab, Yp, c in models: print(lab, 'held-out rel. error %.2e' % (np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
print('saved')
