"""Figure 11 of the paper (fig_laplace_B.pdf): Laplace bands on the learned closure at rho = 0.5, 2 and 5.
Plot code from the 'laplace' block of novelty_figs.py at journal size; no new simulation. The script also prints the pooled
band coverage numbers that novelty_figs.py prints.
Input: results_review/laplace_closure.json. Output: paper_figures/out/fig_laplace_B.pdf.
Run from python_twin/:  python paper_figures/fig11_fig_laplace_B.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300})
INK, RED, BLUE, GRN, ORG, GRY = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22', '#8a939c'
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f); print('saved', n, flush=True)
R = 'results_review/'

d = json.load(open(R+'laplace_closure.json')); z = np.array(d['z'])
runs = {(r['rho'], r['seed']): r for r in d['runs']}
# pooled numbers
for rho in (0.5, 2.0, 5.0):
    rr = [r for r in d['runs'] if r['rho'] == rho]
    ok = [r for r in rr if r['cost_floor_ratio'] < 1.2]
    cin = np.mean(np.concatenate([np.abs(np.array(r['band'][s]['h'])-np.array(r['band'][s]['htrue']))[np.array(r['band'][s]['inside'])]
                                  <= 1.96*np.array(r['band'][s]['sd'])[np.array(r['band'][s]['inside'])] for r in ok for s in ('1', '-1')]))
    sdin = [r['band'][s]['sd_in_med'] for r in ok for s in ('1', '-1')]
    sdout = [r['band'][s]['sd_out_med'] for r in ok for s in ('1', '-1') if r['band'][s]['sd_out_med'] is not None]
    zr = [abs(r['lnFy_err'])/r['sd_lnFy'] for r in rr]
    print('rho=%g: %d of %d fits within 20%% of floor; pooled coverage inside visited range %.2f; median sd inside %.3f-%.3f; outside %s; |err|/sd(lnFy) %.2f-%.2f'
          % (rho, len(ok), len(rr), cin, min(sdin), max(sdin), ('%.2f-%.2f' % (min(sdout), max(sdout))) if sdout else '-', min(zr), max(zr)))
    for r in rr:
        if r['cost_floor_ratio'] >= 1.2:
            print('   excluded (cost/floor %.2f): seed %d, coverage in %.2f / %.2f, median sd %.3f / %.3f, max |h_w-h| %.3f'
                  % (r['cost_floor_ratio'], r['seed'], r['band']['1']['cover_in'], r['band']['-1']['cover_in'], r['band']['1']['sd_in_med'],
                     r['band']['-1']['sd_in_med'], max(np.max(np.abs(np.array(r['band'][s]['h'])-np.array(r['band'][s]['htrue']))) for s in ('1', '-1'))))
FW, FH = 468.0, 330.0   # 2x2: (a)(b) top, (c) bottom-left, legend of (a) in the bottom-right cell
f = plt.figure(figsize=(FW/72, FH/72))
def AX(l, b, w, h): return f.add_axes([l/FW, b/FH, w/FW, h/FH])
axs = [AX(46, 202, 182, 108), AX(280, 202, 182, 108), AX(46, 32, 182, 108)]; LAX = AX(280, 32, 182, 108); LAX.axis('off')
for ax, key, ttl in zip(axs, [(0.5, 0), (2.0, 0), (5.0, 4)],
                        [r'(a) $\rho=0.5$ (stick), seed 0', r'(b) $\rho=2$, seed 0', r'(c) $\rho=5$, seed 4 (cost 1.48$\times$ floor)']):
    r = runs[key]; b = r['band']['1']; h = np.array(b['h']); ht = np.array(b['htrue']); sd = np.array(b['sd']); ins = np.array(b['inside'])
    e = h-ht
    ax.fill_between(z, -1.96*sd, 1.96*sd, color=BLUE, alpha=0.25, lw=0, label=r'95% Laplace band')
    ax.plot(z, e, color=INK, lw=1.2, label=r'$h_{w}-h$ (learned $-$ true)')
    ax.axhline(0, color=GRY, lw=0.6)
    if (~ins).any():
        zi = z[ins]; ax.axvspan(zi.min(), zi.max(), color=GRN, alpha=0.08, lw=0)
        ax.text(0.5*(zi.min()+zi.max()), 0.92, 'visited', transform=ax.get_xaxis_transform(), ha='center', color=GRN, fontsize=8.5)
    ax.set_title(ttl, loc='left'); ax.set_xlabel(r'$z$ (loading branch)'); ax.set_xticks([-1, 0, 1])
    lim = max(np.max(np.abs(e)), np.max(1.96*sd[ins]))*1.4 if key[0] > 1 else 1.0
    ax.set_ylim(-lim, lim)
axs[0].set_ylabel('error in $h(z,+1)$'); hh, ll = axs[0].get_legend_handles_labels(); LAX.legend(hh, ll, loc='center left', frameon=False, borderaxespad=0)
save(f, 'fig_laplace_B')
