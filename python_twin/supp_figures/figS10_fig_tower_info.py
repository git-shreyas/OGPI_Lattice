"""Supplementary Figure S10 (fig_tower_info.pdf): information content and held-out prediction on the 2D lattice tower.
Panels (a), (b) information on ln F_y per sensor channel at rho = 0.75 and 2 (arrow length proportional to the square root
of the diagonal Fisher entry); (c) standard deviation of ln F_y against activation ratio and record length (layout T5, 3%
noise); (d) learned rate factor h(z, s) of the neural closures at rho = 2 and 5 against the true Bouc-Wen law and the Dahl
start; (e) held-out record at rho = 2 (top sensor of T5) for the neural closure, the misspecified Dahl law and the best
linear model; (f) the absolute error on that record against the 3% noise level.
Plot code from tower_figs5.py at journal size (rows [a b c] / [d e] / [f], axes placed in inches); the data, computations
and strings are the same. Unlike most figure scripts, this one re-simulates the held-out record: the truth and the three
model outputs for panels (e) and (f) are integrated with og_exp_tower (about 9 s). The relative errors are printed.
Inputs: results_tower/tower_F.npy, results_tower/tower_T.json, results_tower/tower_o4_main.json,
results_tower/tower_o4_restart.json, results_regime/lintest_tower.json; tower model from og_exp_tower, closure law from og_nn.
Output: supp_figures/out/fig_tower_info.pdf.
Run from python_twin/:  python supp_figures/figS10_fig_tower_info.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
from matplotlib.collections import LineCollection
import og_exp_tower as ex
from og_nn import *
_mt.SHRINK_FACTOR = 0.8
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
TOW = 'results_tower/'
M = ex.M; X = M['X']; RH = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]; F = np.load(TOW+'tower_F.npy')[0]
INK, RED, BLUE, GRN, ORG = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22'
W, H = 6.56, 7.86
f = plt.figure(figsize=(W, H))
def AX(l, b, w, h): return f.add_axes([l/W, b/H, w/W, h/H])   # axes placed in inches
# (a,b) information per channel
for q, rho in enumerate((0.75, 2.0)):
    ax = AX(0.05+1.55*q, 5.96, 1.5, 1.64); Fr = F[RH.index(rho)]; info = np.array([Fr[i][3, 3] for i in range(M['ndof'])]); L = np.sqrt(info/info.max())*4.0
    ax.add_collection(LineCollection([X[[i, j]] for i, j in M['conn']], colors='0.75', linewidths=0.7))
    ax.set_xlim(-5.0, 9.0); ax.set_ylim(-1, 32); ax.set_aspect('equal'); ax.apply_aspect()
    PPU = ax.get_position().width*W*72/14.0   # points per data unit (equal aspect), to size heads relative to arrow length
    for n in range(2, X.shape[0]):
        for c in (0, 1):
            d = M['dofmap'][n, c]; dx, dy_ = (L[d], 0) if c == 0 else (0, L[d])
            if L[d] > 0.05: ax.annotate('', xy=(X[n, 0]+dx, X[n, 1]+dy_), xytext=(X[n, 0], X[n, 1]), arrowprops=dict(arrowstyle='-|>,head_length=0.6,head_width=0.4', color=BLUE if c == 0 else RED, lw=1.1, mutation_scale=min(4.0, 0.5*L[d]*PPU), shrinkA=0, shrinkB=0))
    ax.plot([-4, 4], [0, 0], c=INK, lw=0.9); ax.set_xlim(-5.0, 9.0); ax.set_ylim(-1, 32); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(%s) information on $\\ln F_y$\nper channel, $\\rho=%g$' % ('ab'[q], rho))
    if q == 0: ax0 = ax
ax0.text(0.08, -0.03, 'arrow length $\\propto\\sqrt{F_{i,44}}$;\nblue: horizontal, red: vertical channel', transform=ax0.transAxes,
         fontsize=9.3, color='0.3', va='top', ha='left')
# (c) record-length map
TT = json.load(open(TOW+'tower_T.json')); ax = AX(3.68, 5.66, 2.00, 1.86); Ts = TT['T']
Z = np.array([[s[3] for s in TT['sd'][str(T)]] for T in Ts]); Rg, Tg = np.meshgrid(RH, Ts)
cs = ax.contourf(Rg, Tg, np.log10(Z), levels=np.arange(-4, 2.01, 0.5), cmap='viridis_r'); cb = f.colorbar(cs, cax=AX(5.76, 5.66, 0.11, 1.86)); cb.set_label(r'$\log_{10}$ sd$(\ln F_y)$, T5, 3% noise', fontsize=8.5)
cb.ax.tick_params(labelsize=8.5, width=0.8); cb.outline.set_linewidth(0.8)
cl = ax.contour(Rg, Tg, np.log10(Z), levels=[-2, np.log10(0.03), -1], colors='w', linewidths=1.0); ax.clabel(cl, fmt={-2: '0.01', np.log10(0.03): '0.03', -1: '0.1'}, fontsize=7.5)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_yticks(Ts); ax.set_yticklabels(['%g' % t for t in Ts]); ax.minorticks_off()
ax.set_xticks([0.1, 0.35, 1, 2, 8]); ax.set_xticklabels(['0.1', '0.35', '1', '2', '8']); ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel('record length T [s]'); ax.set_title('(c) Identifiability vs record length')
# (d) learned rate factor
O = json.load(open(TOW+'tower_o4_main.json')); RS = {(x['rho'], x['seed']): x for x in json.load(open(TOW+'tower_o4_restart.json'))}
ax = AX(0.55, 2.50, 2.50, 1.89); z = np.linspace(-0.98, 0.98, 241)
def hcurve(P, s): return np.array([hlaw(float(s), zz, 1.0, P)[0] for zz in z])
for s, ls in ((1, '-'), (-1, '--')):
    ax.plot(z, hcurve(np.array([2.0]), s), c='k', lw=2.0, ls=ls, alpha=.35, label='true Bouc–Wen' if s == 1 else None)
    ax.plot(z, hcurve(np.array([-1.0]), s), c=ORG, lw=0.9, ls=ls, label='Dahl (start)' if s == 1 else None)
    for rho, c in ((2.0, GRN), (5.0, BLUE)):
        for x in [RS.get((y['rho'], y['seed']), y) for y in O if y['method'] == 'nn' and y['rho'] == rho]:
            ax.plot(z, hcurve(np.r_[0.0, x['w']], s), c=c, lw=0.8, ls=ls, alpha=.8, label=(r'closure, $\rho=%g$' % rho) if (s == 1 and x['seed'] == 0) else None)
ax.set_xlabel(r'hysteretic variable $z$'); ax.set_ylabel(r'rate factor $h(z,s)$'); ax.set_ylim(-0.05, 2.1); ax.set_yticks(np.arange(0, 2.01, 0.25)); ax.set_title('(d) Learned joint law on the tower\n(solid: loading, dashed: unloading)', pad=33)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8, borderaxespad=0.15, labelspacing=0.3, columnspacing=1.2, handlelength=1.6, handletextpad=0.5); ax.grid(alpha=.3)
# (e,f) held-out record
OFF = 0.37; rho = 2.0; Ah = ex.amplitude(rho, OFF); ch = ex.LAY_T5[-1]
Yt = ex.truth_data(THETA_NOM, Ah, off=OFF, nbw=np.array([2.0]))
def th_of(e): t = THETA_NOM.copy(); t[3] += e; return t
nn = RS.get((2.0, 0), [x for x in O if x['method'] == 'nn' and x['rho'] == 2.0 and x['seed'] == 0][0])
dh = [x for x in O if x['method'] == 'dahl' and x['rho'] == 2.0 and x['seed'] == 0][0]
lt = [x for x in json.load(open('results_regime/lintest_tower.json')) if x['law'] == 2.0 and x['rho'] == 2.0 and x['seed'] == 0][0]
models = [('neural closure', ex.model_output(th_of(nn['lnFy_err']), Ah, ex.ALL, off=OFF, nbw=np.r_[0.0, nn['w']]), GRN),
          ('misspecified (Dahl)', ex.model_output(th_of(dh['lnFy_err']), Ah, ex.ALL, off=OFF, nbw=np.array([-1.0])), ORG),
          ('best linear model', ex.model_output(np.array(lt['theta']), Ah, ex.ALL, off=OFF, nbw=np.array([2.0])), '0.5')]
t = np.arange(Yt.shape[1])/ex.CFG['fs']; w = (t > 1.6) & (t < 4.6)
ax = AX(3.86, 3.15, 2.44, 1.62); ax.plot(t[w], Yt[ch, w], c='k', lw=1.9, alpha=.35, label='truth')
for lab, Yp, c in models: ax.plot(t[w], Yp[ch, w], c=c, lw=0.8, label='%s (rel. error %.1e)' % (lab, np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
ax.set_xlabel('time [s]'); ax.set_ylabel(r'acceleration at 30 m [m/s$^2$]'); ax.set_title(r'(e) Held-out record, $\rho=2$ (top sensor of T5)'); ax.set_ylim(-7, 8); ax.set_yticks(np.arange(-6, 8.1, 2)); ax.set_xticks(np.arange(1.5, 4.51, 0.5)); ax.grid(alpha=.3)
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.27), ncol=1, frameon=False, borderaxespad=0.0, labelspacing=0.25, handlelength=1.6)
ax = AX(0.55, 0.42, 5.75, 1.28)
for lab, Yp, c in models: ax.semilogy(t[w], np.abs(Yp[ch, w]-Yt[ch, w])+1e-6, c=c, lw=0.7, label=lab)
ax.axhline(0.03*np.sqrt(np.mean(Yt**2)), c='k', ls=':', lw=0.9, label='noise level (3% rms)')
ax.set_xlabel('time [s]'); ax.set_ylabel(r'|error| [m/s$^2$]'); ax.set_ylim(1e-4, 10); ax.set_yticks(10.0**np.arange(-4, 1.1)); ax.set_xticks(np.arange(1.5, 4.51, 0.5)); ax.set_title('(f) Error on the held-out record', pad=16)
ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, borderaxespad=0.1, columnspacing=1.0, handlelength=1.5, handletextpad=0.5); ax.grid(alpha=.3, which='both')

f.savefig(OUTD+'fig_tower_info.pdf', bbox_inches='tight', pad_inches=0.02)
for lab, Yp, c in models: print(lab, 'held-out rel. error %.2e' % (np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)))
print('saved fig_tower_info')
