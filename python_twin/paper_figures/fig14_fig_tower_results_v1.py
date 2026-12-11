"""Figure 14 of the paper (fig_tower_results_v1.pdf): results on the planar tower. (a) sensor placement, (b) closure
identification, (c) learned rate factor, (d) joint-to-joint scatter of F_y, (e) misfit of the common-F_y model.
Plot code from tower_res_v1.py (panels from tower_figs3.py and tower_figs5.py) at journal size, 3 rows x 2 columns.
Load only; hlaw only evaluates the stored closure weights.
Inputs: results_tower/tower_sensors.json, tower_het.json, tower_o4_main.json, tower_o4_restart.json.
Output: paper_figures/out/fig_tower_results_v1.pdf.
Run from python_twin/:  python paper_figures/fig14_fig_tower_results_v1.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from og_nn import hlaw
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
FS = 9.0
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'legend.fontsize': 8.5, 'savefig.dpi': 300, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
                     'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'grid.linewidth': 0.6, 'pdf.fonttype': 42})
BLUE, RED, GRN, ORG = '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22'
TOW = 'results_tower/'
S = json.load(open(TOW+'tower_sensors.json')); Hh = json.load(open(TOW+'tower_het.json'))
O = json.load(open(TOW+'tower_o4_main.json'))
RS = {(x['rho'], x['seed']): x for x in json.load(open(TOW+'tower_o4_restart.json'))}
W, H = 468.0, 530.0; f = plt.figure(figsize=(W/72, H/72)); f.subplots_adjust(left=0, right=1, bottom=0, top=1)
def A(x0, y0, w, h): return f.add_axes([x0/W, y0/H, w/W, h/H])
# 3 rows x 2 columns: (a) (b) / (c) (d) / (e) centred; legends of (a), (b) below their axes, of (d) to its right
XL, XR, AW = 46, 284, 178
ax = [A(XL, 422, AW, 92), A(XR, 422, AW, 92), A(XL, 188, AW, 118), A(XR, 188, 118, 118), A(128, 36, AW, 92)]
LB = dict(loc='upper center', bbox_to_anchor=(0.5, -0.30), labelspacing=0.3, borderpad=0.35, handlelength=1.8)
# (a) sensor placement (tower_figs3.py panel a)
k5 = [s for s in S if s['k'] == 5]; r = [s['rho'] for s in k5]
ax[0].loglog(r, [s['sd_best'] for s in k5], 's-', c=GRN, label='D-optimal (greedy = exhaustive)')
ax[0].loglog(r, [s['sd_T5'] for s in k5], 'o-', c=BLUE, label='layout T5 (legs only)')
ax[0].loglog(r, [s['sd_median_random'] for s in k5], '^--', c='0.5', label='median of random layouts')
ax[0].set_xticks([0.5, 0.75, 1, 2, 4]); ax[0].set_xticklabels(['0.5', '0.75', '1', '2', '4']); ax[0].minorticks_off(); ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel(r'CRLB sd$(\ln F_y)$, 5 sensors'); ax[0].set_title('(a) Sensor placement on the tower'); ax[0].legend(**LB); ax[0].grid(alpha=.3, which='both')
# (b) closure identification (tower_figs3.py panel b)
meth = [('oracle', 'oracle (true law)', '0.35'), ('dahl', 'misspecified (Dahl)', ORG), ('nn', 'neural closure', GRN)]
rhos = sorted(set(x['rho'] for x in O))
for j, (m, lab, c) in enumerate(meth):
    for i, rho in enumerate(rhos):
        v = [x for x in O if x['method'] == m and x['rho'] == rho]
        ok = [RS.get((x['rho'], x['seed']), x)['heldout'] if m == 'nn' else x['heldout'] for x in v]; bad = [x['heldout'] for x in v if m == 'nn' and x['cost']/x['cost_floor'] >= 1.5]
        xx = i+(j-1)*0.22
        ax[1].scatter(np.full(len(ok), xx), ok, c=c, s=26, label=lab if i == 0 else None, zorder=3)
        ax[1].scatter(np.full(len(bad), xx), bad, facecolors='none', edgecolors=c, s=26, marker='o', zorder=3, label=(lab+', stalled first try') if (i == 0 and m == 'nn') else None)
ax[1].set_yscale('log'); ax[1].set_xticks(range(len(rhos))); ax[1].set_xticklabels([r'$\rho=%g$' % x for x in rhos]); ax[1].set_ylabel('held-out relative error')
ax[1].set_title('(b) Closure on the tower (T5, 3 seeds)'); ax[1].legend(**LB); ax[1].grid(alpha=.3, which='both')
# (c) learned rate factor (tower_figs5.py panel d)
z = np.linspace(-0.98, 0.98, 241)
def hcurve(P, s): return np.array([hlaw(float(s), zz, 1.0, P)[0] for zz in z])
for s, ls in ((1, '-'), (-1, '--')):
    ax[2].plot(z, hcurve(np.array([2.0]), s), c='k', lw=2.4, ls=ls, alpha=.35, label='true Bouc–Wen' if s == 1 else None)
    ax[2].plot(z, hcurve(np.array([-1.0]), s), c=ORG, lw=1.0, ls=ls, label='Dahl (start)' if s == 1 else None)
    for rho, c in ((2.0, GRN), (5.0, BLUE)):
        for x in [RS.get((y['rho'], y['seed']), y) for y in O if y['method'] == 'nn' and y['rho'] == rho]:
            ax[2].plot(z, hcurve(np.r_[0.0, x['w']], s), c=c, lw=0.9, ls=ls, alpha=.8, label=(r'closure, $\rho=%g$' % rho) if (s == 1 and x['seed'] == 0) else None)
ax[2].set_xlabel(r'hysteretic variable $z$'); ax[2].set_ylabel(r'rate factor $h(z,s)$'); ax[2].set_ylim(-0.05, 2.1); ax[2].set_title('(c) Learned joint law on the tower\n(solid: loading, dashed: unloading)', fontsize=FS)
ax[2].legend(loc='upper center', labelspacing=0.25, borderpad=0.3, handlelength=1.6); ax[2].grid(alpha=.3)
# (d) scatter of slip loads (tower_figs3.py panel c)
mk = {0.1: 'o', 0.2: 's', 0.3: '^'}; cr = {0.75: '#8e44ad', 2.0: BLUE, 5.0: RED}
for q in Hh:
    ax[3].scatter(q['wmean_lnf'], q['lnFy_err'], marker=mk[q['cov']], c=cr[q['rho']], s=22, alpha=.85)
lim = [-0.55, 0.15]; ax[3].plot(lim, lim, 'k--', lw=0.8); ax[3].set_xlim(lim); ax[3].set_ylim(lim); ax[3].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
for rho, c in cr.items(): ax[3].scatter([], [], c=c, label=r'$\rho=%g$' % rho)
for cv, m_ in mk.items(): ax[3].scatter([], [], marker=m_, c='0.4', label='COV %.0f%%' % (100*cv))
ax[3].set_xlabel(r'activity-weighted mean of $\ln(F_{y,e}/F_y)$'); ax[3].set_ylabel(r'identified $\ln F_y$ error (common-$F_y$ model)')
ax[3].set_title('(d) Joint-to-joint scatter of $F_y$'); ax[3].legend(loc='center left', bbox_to_anchor=(1.03, 0.5), labelspacing=0.35, borderpad=0.35, handlelength=1.0, handletextpad=0.5, borderaxespad=0); ax[3].grid(alpha=.3)
# (e) misfit reveals scatter only above slip (tower_figs3.py panel d)
for rho, c in cr.items():
    for i, cv in enumerate((0.1, 0.2, 0.3)):
        v = [q['cost_floor'] for q in Hh if q['rho'] == rho and q['cov'] == cv]
        ax[4].scatter(np.full(len(v), i+{0.75: -0.2, 2.0: 0, 5.0: 0.2}[rho]), v, c=c, s=20, label=r'$\rho=%g$' % rho if i == 0 else None)
ax[4].axhline(1.5, c='k', ls='--', lw=0.8); ax[4].text(0.02, 1.76, 'fit threshold', ha='left', fontsize=8.5, transform=matplotlib.transforms.blended_transform_factory(ax[4].transAxes, ax[4].transData))
ax[4].set_yscale('log'); ax[4].set_xticks(range(3)); ax[4].set_xticklabels(['COV 10%', 'COV 20%', 'COV 30%']); ax[4].set_ylabel('final cost / noise floor')
ax[4].set_title('(e) Misfit of the common-$F_y$ model'); ax[4].legend(loc='center left', bbox_to_anchor=(1.03, 0.5), labelspacing=0.35, borderpad=0.35, handlelength=1.0, handletextpad=0.5, borderaxespad=0); ax[4].grid(alpha=.3, which='both')
f.savefig(OUT+'fig_tower_results_v1.pdf', bbox_inches='tight', pad_inches=0.05)
print('saved fig_tower_results_v1')
