"""Supplementary Figure S7 (fig_timehist.pdf): held-out acceleration time histories of the 12-DOF lattice at rho = 2
(level-3 sensor, t = 1-3 s); (a) operator-guided neural closure and oracle against the truth, (b) misspecified (Dahl)
law and soft-penalty PINN against the truth, (c) absolute error of the four models with their relative errors over all
channels. Plot code from the fig_timehist block of paper_figs2.py at journal size (full text width); only the figure
size, font sizes, line widths and legend placement differ. paper_figs2.py reads the same files under their earlier
names o4_main.json and pinn2_causal100_s0.json. The script integrates the equations of motion once for the truth and
once for each of the four fitted models; the relative errors are printed.
Inputs: results_o4_main.json, results_softpinn/pinn2_causal100_s0.json; lattice model from og_exp_nn.
Output: supp_figures/out/fig_timehist.pdf.
Run from python_twin/:  python supp_figures/figS07_fig_timehist.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
import og_exp_nn as ex
from og_nn import *
_mt.SHRINK_FACTOR = 0.8
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
M_ = ex._M; ND = M_['ndof']; ALL = np.arange(ND)
O4 = json.load(open('results_o4_main.json')); PINN = json.load(open('results_softpinn/pinn2_causal100_s0.json'))[0]
def p_of(rec):
    th = THETA_NOM.copy(); th[3] = THETA_NOM[3]+rec['lnFy_err']; return th
def law_of(rec):
    m = rec['method']
    return np.array([2.0]) if m == 'oracle' else (np.array([-1.0]) if m == 'dahl' else np.r_[0.0, rec['w']])
def pick(method, rho, seed=0): return [x for x in O4 if x['method'] == method and x['rho'] == rho and x['seed'] == seed][0]

rho = 2.0; off = 0.37; Ah = ex.amplitude(rho, off); Yt = ex.truth_data(THETA_NOM, Ah, off=off); ch = 8; tt = np.arange(Yt.shape[1])/200.0
preds = [('oracle', pick('oracle', rho), 'C2'), ('neural closure', pick('nn', rho), 'C0'), ('misspecified (Dahl)', pick('dahl', rho), 'C1'), ('soft PINN', PINN, 'C3')]
Yp = {}
for lab, rec, c in preds:
    law = law_of(rec) if rec.get('method') in ('oracle', 'dahl', 'nn') else np.r_[0.0, rec['w']]
    Yp[lab] = ex.model_output(p_of(rec), Ah, ALL, off=off, nbw=law)
f, ax = plt.subplots(3, 1, figsize=(6.78, 6.0), sharex=True)
w = (tt >= 1.0) & (tt <= 3.0)
ax[0].plot(tt[w], Yt[ch, w], 'k', lw=1.8, label='truth'); ax[0].plot(tt[w], Yp['neural closure'][ch, w], 'C0--', lw=1.1, label='neural closure'); ax[0].plot(tt[w], Yp['oracle'][ch, w], 'C2:', lw=1.1, label='oracle')
ax[1].plot(tt[w], Yt[ch, w], 'k', lw=1.8, label='truth'); ax[1].plot(tt[w], Yp['misspecified (Dahl)'][ch, w], 'C1', lw=1.1, label='misspecified (Dahl)'); ax[1].plot(tt[w], Yp['soft PINN'][ch, w], 'C3', lw=1.1, label='soft PINN (causal + L-BFGS)')
for lab, rec, c in preds:
    rel = np.linalg.norm(Yp[lab]-Yt)/np.linalg.norm(Yt); print('%s rel. error %.3e' % (lab, rel))
    ax[2].semilogy(tt[w], np.abs(Yp[lab][ch, w]-Yt[ch, w])+1e-6, c=c, lw=0.8, label='%s (rel. error %.1e)' % (lab, rel))
for a_, tl in zip(ax, ('(a) operator-guided closure and oracle', '(b) misspecified law and soft-penalty PINN', '(c) absolute error')):
    a_.set_title(tl, loc='left', fontsize=FS); a_.grid(alpha=.3)
    if a_ is not ax[2]: a_.legend(loc='upper left', ncol=1, labelspacing=0.3, borderpad=0.35, handlelength=2.2, framealpha=0.95)
ax[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, columnspacing=1.6, labelspacing=0.3, handlelength=2.0)
ax[0].set_ylabel(r'acc. [m/s$^2$]'); ax[1].set_ylabel(r'acc. [m/s$^2$]'); ax[2].set_ylabel(r'$|\Delta a|$ [m/s$^2$]'); ax[2].set_xlabel('time [s] (held-out record, level-3 sensor)')
f.tight_layout(h_pad=0.6)
f.savefig(OUTD+'fig_timehist.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_timehist')
