"""Supplementary Figure S4 (fig_profile_A.pdf): profile likelihood of ln F_y against the Cramer-Rao (Wald) bound,
Delta chi^2 of the profile against (ln F_y - ln F_y_hat)/sd_CR for each law, rho and seed, with the quadratic Wald
profile, the 95 % threshold 3.841 and the position of the true value; panel (a) Bouc-Wen n = 2, panel (b) Dahl i = 1.
Plot code from the profile block of novelty_figs.py at the width used in the Supplementary Material (figure size, font
sizes, line widths and legend placement differ; data and computations are the same); the PNG copy is not written. The
per-case summary (profile interval against the Wald width, coverage of the true value) is printed instead of being
written to results_review/profile_summary.json as novelty_figs.py does.
Input: results_review/profile_lnFy_v3.json. Output: supp_figures/out/fig_profile_A.pdf.
Run from python_twin/:  python supp_figures/figS04_fig_profile_A.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.8                     # smaller sub- and superscripts, as in the Supplementary Material
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'lines.linewidth': 1.3,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.4})
INK, RED, BLUE, GRN, ORG, GRY = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22', '#8a939c'
R = 'results_review/'

d = json.load(open(R+'profile_lnFy_v3.json'))
CRB = {(c['law'], c['rho']): c for c in d['crb']}
laws = sorted(set(r['law'] for r in d['runs'])); rhos = sorted(set(r['rho'] for r in d['runs']))
summ = []
for r in d['runs']:
    P = r['profile']; psi = np.array([p['psi'] for p in P]); dc = np.array([p['dchi2'] for p in P]); k0 = int(np.argmin(dc))
    truth = psi[k0]-r['lnFy_hat_err']
    lo = hi = None
    for k in range(k0, len(P)-1):
        if dc[k] < 3.841 <= dc[k+1]: hi = psi[k]+(3.841-dc[k])/(dc[k+1]-dc[k])*(psi[k+1]-psi[k]); break
    for k in range(k0, 0, -1):
        if dc[k] < 3.841 <= dc[k-1]: lo = psi[k]-(3.841-dc[k])/(dc[k-1]-dc[k])*(psi[k]-psi[k-1]); break
    c = CRB[(r['law'], r['rho'])]
    summ.append(dict(law=r['law'], rho=r['rho'], seed=r['seed'], mle_err=r['lnFy_hat_err'],
                     lo=None if lo is None else float(lo-psi[k0]), hi=None if hi is None else float(hi-psi[k0]),
                     width=None if (lo is None or hi is None) else float(hi-lo), wald_width=float(2*1.96*c['sd_marg']),
                     cover=bool(r['dchi2_truth'] < 3.841), dchi2_truth=r['dchi2_truth'], monotone=r['monotone']))
fmt = lambda v: 'open' if v is None else '%+.3f' % v
for law in laws:
    for rho in rhos:
        S = sorted([s for s in summ if s['law'] == law and s['rho'] == rho], key=lambda s: s['seed'])
        if not S: continue
        W = [s['width']/s['wald_width'] for s in S if s['width'] is not None]
        asym = [-s['lo']/s['hi'] for s in S if s['lo'] is not None and s['hi'] is not None and s['hi'] > 0]
        print('%-9s rho=%.2f  Wald width %.4f | width/Wald %s | lower %s | upper %s | lower/upper %s | truth covered %d/%d | dchi2(truth) %s | MLE err %s | monotone %d/%d'
              % (law, rho, S[0]['wald_width'], ', '.join('%.2f' % w for w in W) or '-', ', '.join(fmt(s['lo']) for s in S),
                 ', '.join(fmt(s['hi']) for s in S), ', '.join('%.2f' % a for a in asym) or '-', sum(s['cover'] for s in S), len(S),
                 ', '.join('%.2f' % s['dchi2_truth'] for s in S), ', '.join('%+.3f' % s['mle_err'] for s in S), sum(s['monotone'] for s in S), len(S)))
print('overall coverage %d/%d' % (sum(s['cover'] for s in summ), len(summ)))
# Delta chi2 against (psi - MLE)/sd_W, sd_W = marginal CRB sd; the Wald (quadratic) profile is x^2
f, axs = plt.subplots(1, len(laws), figsize=(6.78, 2.85), sharey=True)
cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(rhos)))
for ax, law in zip(np.atleast_1d(axs), laws):
    for rho, col in zip(rhos, cols):
        RR = [x for x in d['runs'] if x['law'] == law and x['rho'] == rho]
        if not RR: continue
        sdw = CRB[(law, rho)]['sd_marg']
        for r in RR:
            P = r['profile']; psi = np.array([p['psi'] for p in P]); dc = np.array([p['dchi2'] for p in P]); k0 = int(np.argmin(dc))
            ax.plot((psi-psi[k0])/sdw, dc, color=col, lw=0.9, alpha=0.85, label=r'$\rho=%g$' % rho if r['seed'] == min(x['seed'] for x in RR) else None)
            tr = psi[k0]-r['lnFy_hat_err']; ax.plot([(tr-psi[k0])/sdw], [r['dchi2_truth']], 'o', ms=2.5, color=col)
    x = np.linspace(-3, 3, 200); ax.plot(x, x**2, color=INK, lw=0.8, ls=':', label='Wald (Cramér–Rao)')
    ax.axhline(3.841, color=RED, lw=0.7, ls='--'); ax.set_xlim(-3, 3); ax.set_ylim(0, 10)
    ax.set_xlabel(r'$(\ln F_y-\ln\hat F_y)/\mathrm{sd}_{\rm CR}$')
    ax.set_title({'BW n=2': r'(a) Bouc–Wen $n=2$', 'Dahl i=1': r'(b) Dahl $i=1$'}.get(law, law), loc='left')
np.atleast_1d(axs)[0].set_ylabel(r'$\Delta\chi^2$ (profile)')
for ax in np.atleast_1d(axs): ax.legend(frameon=False, loc='upper center', fontsize=8)
f.tight_layout(); f.savefig(OUTD+'fig_profile_A.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
print('saved fig_profile_A')
