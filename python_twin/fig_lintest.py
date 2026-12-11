"""Figure: linearity-test regime detector on the lattice and the tower."""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mac2_common import *
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
LAWV = {'BW m=2': 2.0, 'BW m=4': 4.0, 'Dahl m=1': -1.0}; COL = {'BW m=2': '#1f5fa8', 'BW m=4': '#7b2cbf', 'Dahl m=1': '#e67e22'}
LBL = {'BW m=2': r'Bouc–Wen $m=2$', 'BW m=4': r'Bouc–Wen $m=4$', 'Dahl m=1': r'Dahl $m=1$'}
SD = sd_curves(); Bc = brackets_cont()
def med(R, lab, r): return np.median([x['cost_floor'] for x in R if x['law'] == LAWV[lab] and x['rho'] == r])
def detect(R, lab): return crossing(RHOS, [med(R, lab, r) for r in RHOS])
MACb = {('lattice', 'BW m=2'): 0.87, ('lattice', 'BW m=4'): 0.87, ('lattice', 'Dahl m=1'): 1.22,
        ('tower', 'BW m=2'): 2.83, ('tower', 'BW m=4'): 1.73, ('tower', 'Dahl m=1'): 2.83}
f, ax = plt.subplots(1, 3, figsize=(14.5, 3.9), gridspec_kw={'width_ratios': [1.15, 1.1, 1.1]})
for st, ls in (('lattice', '--'), ('tower', '-')):
    R = json.load(open('lintest_%s.json' % st))
    for lab in LAWN:
        ax[0].loglog(RHOS, [med(R, lab, r) for r in RHOS], ls, marker='o', ms=3, c=COL[lab], lw=1.5 if st == 'tower' else 1.0,
                     label='%s, %s' % (st, LBL[lab]))
ax[0].axhline(1.5, c='k', lw=0.8, ls=':'); ax[0].text(0.105, 1.7, 'threshold 1.5', fontsize=7)
ax[0].set_xlabel(r'activation ratio $\rho$'); ax[0].set_ylabel('best linear fit: cost / noise floor'); ax[0].set_title('(a) Linearity test (5 sensors, 3% noise)')
ax[0].legend(fontsize=6.2, ncol=1, loc='upper left'); ax[0].grid(alpha=.3, which='both')
y = 0; ticks = []
for st in ('lattice', 'tower'):
    R = json.load(open('lintest_%s.json' % st))
    for lab in LAWN:
        b = Bc[(st, lab)]; ax[1].plot(b, [y, y], c=COL[lab], lw=7, alpha=.35, solid_capstyle='butt')
        ax[1].plot(detect(R, lab), y, 'o', c=COL[lab], ms=7, mec='k', label='linearity test' if y == 0 else None)
        ax[1].plot(MACb[(st, lab)], y, 'x', c='k', ms=7, mew=1.5, label='MAC clustering' if y == 0 else None)
        ticks.append('%s\n%s' % (st, LBL[lab])); y += 1
ax[1].set_yticks(range(len(ticks))); ax[1].set_yticklabels(ticks, fontsize=7); ax[1].set_xscale('log'); ax[1].set_xlim(0.2, 3.5); ax[1].invert_yaxis()
ax[1].set_xticks([0.25, 0.5, 1, 2, 3]); ax[1].set_xticklabels(['0.25', '0.5', '1', '2', '3']); ax[1].minorticks_off()
ax[1].set_xlabel(r'activation ratio $\rho$'); ax[1].set_title(r'(b) Detected boundary vs Fisher bracket (bars)'); ax[1].legend(fontsize=7, loc='upper right'); ax[1].grid(alpha=.3, axis='x')
y = 0; ticks = []
for st in ('lattice', 'tower'):
    for nz, mk in ((0.01, 'v'), (0.03, 'o'), (0.10, '^')):
        fn = 'lintest_%s.json' % st if nz == 0.03 else 'lintest_%s_n%.2f.json' % (st, nz)
        if not os.path.exists(fn): continue
        R = json.load(open(fn))
        for k, lab in enumerate(LAWN):
            sd = SD[(st, lab)]*nz/0.03; b = (rho_at(sd, 0.1), rho_at(sd, 0.01)); yy = y+0.22*(k-1)
            if b[0] and b[1]: ax[2].plot(b, [yy, yy], c=COL[lab], lw=4, alpha=.35, solid_capstyle='butt')
            d = detect(R, lab)
            if d: ax[2].plot(d, yy, mk, c=COL[lab], ms=5.5, mec='k')
        ticks.append('%s, %g%% noise' % (st, 100*nz)); y += 1
ax[2].set_yticks(range(len(ticks))); ax[2].set_yticklabels(ticks, fontsize=7); ax[2].set_xscale('log'); ax[2].invert_yaxis()
ax[2].set_xticks([0.1, 0.25, 0.5, 1, 2]); ax[2].set_xticklabels(['0.1', '0.25', '0.5', '1', '2']); ax[2].minorticks_off()
ax[2].set_xlabel(r'activation ratio $\rho$'); ax[2].set_title('(c) Noise level: detector follows the bracket'); ax[2].grid(alpha=.3, axis='x')
for lab in LAWN: ax[2].plot([], [], c=COL[lab], lw=4, alpha=.5, label=LBL[lab])
for mk, nz in (('v', 1), ('o', 3), ('^', 10)): ax[2].plot([], [], mk, c='0.5', mec='k', label='%d%% noise' % nz)
ax[2].set_xlim(0.1, 1.25); ax[2].legend(fontsize=6.6, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
plt.tight_layout(); f.savefig(OUT+'fig_lintest.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_lintest.png', bbox_inches='tight'); print('saved')
