"""Figure 16 of the paper (fig_synthesis.pdf): what can be learned at each activation ratio on the planar tower, panels
(a)-(f). Plot code from the fig_synthesis block of fig_explain.py at journal size (3 rows x 2 columns). Load only, plus the
static tangent eigen-analysis of the stored median fitted parameters for panel (f), as in fig_explain.py. The script prints
the equivalent first frequency (fr) and damping (zt) of panel (f).
Inputs: results_explain/sens_tower.npz, results_tower/tower_ident.json, results_theory/theoryB_tower.json,
results_regime/lintest_tower.json, results_theory/theoryC_tower.json, results_tower/tower_o4_main.json,
results_tower/tower_o4_restart.json; tower model from og_exp_tower. Output: paper_figures/out/fig_synthesis.pdf.
Run from python_twin/:  python paper_figures/fig16_fig_synthesis.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
FIGH, YB, YD = 5.5, (1.5e-4, 1.5e3), (7e-4, 8.0)   # figure height [in]; y-limits of panels (b) and (d)
OUTD = 'paper_figures/out/'; os.makedirs(OUTD, exist_ok=True)
BLUE, RED, GRN, ORG, INK = '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#1d2733'
FS = 8.5
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'savefig.dpi': 300, 'lines.linewidth': 1.0, 'lines.markersize': 4.0,
                     'axes.linewidth': 0.6, 'grid.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25,
                     'legend.handlelength': 1.6, 'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.3, 'axes.titlepad': 3.0,
                     'pdf.fonttype': 42})
FS_SMALL = FS; FS_LAB = FS
Z = np.load('results_explain/sens_tower.npz'); RH = list(Z['rhos'])
TI = json.load(open('results_tower/tower_ident.json')); TB = json.load(open('results_theory/theoryB_tower.json')); LT = json.load(open('results_regime/lintest_tower.json'))
TC = json.load(open('results_theory/theoryC_tower.json')); O = json.load(open('results_tower/tower_o4_main.json')); RS = {(x['rho'], x['seed']): x for x in json.load(open('results_tower/tower_o4_restart.json'))}
Rr = np.array(RH); f, ax = plt.subplots(3, 2, figsize=(6.5, FIGH), sharex=True); ax = ax.ravel()
def bands(a_):
    a_.axvspan(0.08, 0.47, color='#eef2f7', zorder=0); a_.axvspan(0.47, 1.0, color='#fff3e0', zorder=0); a_.axvspan(1.0, 9, color='#eaf3ea', zorder=0)
    a_.set_xscale('log'); a_.set_xlim(0.08, 9); a_.grid(alpha=.3, which='both')
npk = np.array(TI['BW n=2']['npk'])[:, 16:40]
bands(ax[0]); ax[0].plot(Rr, (npk >= 0.8).sum(1), 'o-', c=INK, label=r'peak $\geq0.8F_y$'); ax[0].plot(Rr, (npk >= 0.5).sum(1), 's--', c='0.5', ms=3.5, label=r'peak $\geq0.5F_y$')
ax[0].set_ylabel('number of braces (of 24)'); ax[0].set_title('(a) Joints that approach slip'); ax[0].legend(loc='center left')
ax[0].text(0.11, 15, 'stick', fontsize=FS_LAB, color='0.35', weight='bold'); ax[0].text(0.52, 15, 'onset', fontsize=FS_LAB, color='#b35c00', weight='bold'); ax[0].text(1.6, 15, 'slip', fontsize=FS_LAB, color=GRN, weight='bold')
bands(ax[1]); x = [q for q in TB if q['law'] == 2.0]
ax[1].loglog(Rr, [s[3] for s in TI['BW n=2']['sd']], 'o-', c=INK, label=r'all 5 parameters unknown')
ax[1].loglog(Rr, [q['I_k']**-0.5 for q in x], 's-', c=BLUE, label=r'$\kappa$ known (Cor. 1)'); ax[1].loglog(Rr, TI['BW n=2']['sdc'], '^:', c='0.5', label='all others known')
ax[1].axhspan(0.01, 0.1, color='k', alpha=.06); ax[1].text(8.5, 0.03, r'$\tau\in[0.01,0.1]$', fontsize=FS_SMALL, ha='right', va='center'); ax[1].set_ylabel(r'Cramér–Rao sd$(\ln F_y)$'); ax[1].set_title('(b) Can the slip load be determined?'); ax[1].legend(loc='upper right'); ax[1].set_ylim(YB)
bands(ax[2]); med = [np.median([q['cost_floor'] for q in LT if q['law'] == 2.0 and q['rho'] == r]) for r in RH]
ax[2].loglog(Rr, med, 'o-', c=INK, label='best linear fit'); ax[2].axhline(1.5, c='k', ls='--', lw=0.8); ax[2].axhline(chi2.ppf(1-1e-3, 8002)/8005, c=RED, ls=':', lw=1)
ax[2].text(0.09, 1.9, 'threshold 1.5', fontsize=FS_SMALL); ax[2].text(8.5, np.sqrt(0.3*chi2.ppf(1-1e-3, 8002)/8005), r'threshold $\alpha=10^{-3}$', fontsize=FS_SMALL, color=RED, ha='right', va='center'); ax[2].set_ylim(0.3, None)  # labels clear of their lines and the frame
ax[2].set_ylabel('cost / noise floor'); ax[2].set_title('(c) Does a linear model still fit? (detector)')
bands(ax[3])
for meth, c_, lab in (('oracle', '0.4', 'true law, $F_y$ fitted'), ('dahl', ORG, 'misspecified (Dahl)'), ('nn', GRN, 'neural closure (after restart)')):
    rr = sorted(set(q['rho'] for q in O)); mv = [np.median([RS.get((q['rho'], q['seed']), q)['heldout'] if meth == 'nn' else q['heldout'] for q in O if q['method'] == meth and q['rho'] == r]) for r in rr]
    ax[3].loglog(rr, mv, 'o-', c=c_, label=lab)
ax[3].axhline(0.03, c='k', ls=':', lw=0.8); ax[3].text(0.09, 0.034, 'noise level', fontsize=FS_SMALL); ax[3].set_ylabel('held-out relative error')
ax[3].set_title('(d) Can the joint law be learned?'); ax[3].legend(loc='upper left'); ax[3].set_ylim(YD)
bands(ax[4]); rr = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0]; N = TC['2.0']['N']; cs_ = chi2.ppf(1-1e-3, N-1)/N
cm = [100*np.sqrt(np.expm1(min((N*(cs_-1)+1)/TC[str(r)]['trG'], 50))) for r in rr]
ax[4].loglog(rr, cm, 'o-', c=INK); ax[4].axhspan(10, 30, color=GRN, alpha=.08); ax[4].text(8.5, 33, 'typical bolt-preload\nscatter', fontsize=FS_SMALL, ha='right', va='bottom')  # in the empty upper right, just above the band, clear of the curve
ax[4].set_ylim(0.5, 300); ax[4].set_ylabel('smallest detectable COV [%]'); ax[4].set_xlabel(r'activation ratio $\rho$'); ax[4].set_title('(e) Can joint-to-joint scatter be seen?')
bands(ax[5]); import og_exp_tower as ex
from og_nn import params_from_theta, init_tangent, rayleigh, ALPHA
Mm = ex.M; fr, zt = [], []
for r in RH:
    th = np.array(np.median([q['theta'] for q in LT if q['law'] == 2.0 and q['rho'] == r], axis=0)); k1, k2, F1, x1 = params_from_theta(Mm, th)
    K = init_tangent(Mm['X'], Mm['conn'], Mm['dofmap'], Mm['L0'], k1, Mm['isj'], k2, F1, ALPHA, np.array([2.0]), Mm['ndof']); fr.append(rayleigh(K, Mm['M'], x1)[1][0]); zt.append(100*x1)
ax[5].plot(Rr, fr, 'o-', c=BLUE); a2 = ax[5].twinx(); a2.plot(Rr, zt, 's--', c=RED); ax[5].set_ylabel('equivalent first frequency [Hz]', color=BLUE); a2.set_ylabel('equivalent damping [%]', color=RED)
ax[5].set_xlabel(r'activation ratio $\rho$'); ax[5].set_title('(f) What a modal test would see')
for a_ in list(ax)+[a2]: a_.tick_params(labelsize=FS)
from matplotlib.ticker import LogLocator
for a_ in (ax[1], ax[3]): a_.yaxis.set_major_locator(LogLocator(base=10, numticks=30))
plt.tight_layout(); f.savefig(OUTD+'fig_synthesis.pdf', bbox_inches='tight'); plt.close(f)
print('fr', np.round(fr, 6)); print('zt', np.round(zt, 6)); print('saved fig_synthesis')
