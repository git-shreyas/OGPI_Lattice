"""Figures and summary numbers for the four additions of 5 Dec 2026 (no new simulation; reads stored results).
  orbit    -> fig_orbit_B      (Paper B, B1: rate-law penalties along the scale orbit)       results_review/b1_orbit.json
  laplace  -> fig_laplace_B    (Paper B, B3: Laplace bands on the learned closure)            results_review/laplace_closure.json
  profile  -> fig_profile_A    (Paper A, A4: profile likelihood of ln F_y vs Cramer-Rao bound) results_review/profile_lnFy.json
Run from python_twin/:  python novelty_figs.py [orbit laplace profile]"""
import os, sys, json, numpy as np, matplotlib
os.chdir(os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
INK, RED, BLUE, GRN, ORG, GRY = '#1d2733', '#c0392b', '#1f5fa8', '#2e7d32', '#e67e22', '#8a939c'
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f); print('saved', n, flush=True)
WHICH = sys.argv[1:] or ['orbit', 'laplace', 'profile']
R = 'results_review/'

if 'orbit' in WHICH:
    d = json.load(open(R+'b1_orbit.json')); lam = np.array([r['lam'] for r in d['rows']])
    Pz = np.array([r['Pz'] for r in d['rows']]); PF = np.array([r['PF'] for r in d['rows']])
    f, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.loglog(lam[1:], Pz[1:], 'o-', color=RED, ms=3.5, label=r'residual in units of $z$')
    ax.loglog(lam[1:], PF[1:], 's-', color=BLUE, ms=3.5, label='residual in force units')
    ax.axhline(Pz[0], color=GRY, ls=':', lw=1); ax.text(1.6, Pz[0]*1.6, 'true trajectory (both)', color=GRY, fontsize=7)
    ax.axhline(d['elastic_limit'], color=BLUE, ls='--', lw=0.8)
    ax.text(1.6, d['elastic_limit']*1.35, 'elastic limit', color=BLUE, fontsize=7)
    ll = np.array([10, 1000]); ax.loglog(ll, 0.15*8.0*ll**-2.0, color=RED, lw=0.6, ls='--'); ax.text(14, 0.15*8.0*14**-2*0.12, r'$\propto\lambda^{-2}$', color=RED, fontsize=7.5)
    ax.set_xlabel(r'scale factor $\lambda$ ($F_y\to\lambda F_y$, $z\to z/\lambda$)'); ax.set_ylabel(r'rate penalty / mean square of $\dot z$')
    ax.set_ylim(3e-6, 60); ax.legend(loc='lower left', frameon=False)
    print('relative rms rate residual on the orbit as lambda -> inf (z units, relative to own dz): %.3f' % np.sqrt(d['elastic_limit'])); cross = np.sqrt(PF[-1]/Pz[0]); print('z-unit penalty below the true-trajectory value for lambda > %.0f' % cross)
    save(f, 'fig_orbit_B')

if 'laplace' in WHICH:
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
    f, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, key, ttl in zip(axs, [(0.5, 0), (2.0, 0), (5.0, 4)],
                            [r'(a) $\rho=0.5$ (stick), seed 0', r'(b) $\rho=2$, seed 0', r'(c) $\rho=5$, seed 4 (cost 1.48$\times$ floor)']):
        r = runs[key]; b = r['band']['1']; h = np.array(b['h']); ht = np.array(b['htrue']); sd = np.array(b['sd']); ins = np.array(b['inside'])
        e = h-ht
        ax.fill_between(z, -1.96*sd, 1.96*sd, color=BLUE, alpha=0.25, lw=0, label=r'95% Laplace band')
        ax.plot(z, e, color=INK, lw=1.2, label=r'$h_{w}-h$ (learned $-$ true)')
        ax.axhline(0, color=GRY, lw=0.6)
        if (~ins).any():
            zi = z[ins]; ax.axvspan(zi.min(), zi.max(), color=GRN, alpha=0.08, lw=0)
            ax.text(0.5*(zi.min()+zi.max()), 0.92, 'visited', transform=ax.get_xaxis_transform(), ha='center', color=GRN, fontsize=7)
        ax.set_title(ttl, loc='left'); ax.set_xlabel(r'$z$ (loading branch)')
        lim = max(np.max(np.abs(e)), np.max(1.96*sd[ins]))*1.4 if key[0] > 1 else 1.0
        ax.set_ylim(-lim, lim)
    axs[0].set_ylabel('error in $h(z,+1)$'); axs[0].legend(loc='lower left', frameon=False)
    f.tight_layout(); save(f, 'fig_laplace_B')

if 'profile' in WHICH:
    d = json.load(open(R+'profile_lnFy_v3.json'))
    CRB = {(c['law'], c['rho']): c for c in d['crb']}
    laws = sorted(set(r['law'] for r in d['runs'])); rhos = sorted(set(r['rho'] for r in d['runs']))
    PT = None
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
    json.dump(summ, open(R+'profile_summary.json', 'w'), indent=1)
    # Delta chi2 against (psi - MLE)/sd_W, sd_W = marginal CRB sd; the Wald (quadratic) profile is x^2
    f, axs = plt.subplots(1, len(laws), figsize=(7.4, 2.9), sharey=True)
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
        x = np.linspace(-3, 3, 200); ax.plot(x, x**2, color=INK, lw=0.8, ls=':', label='Wald (Cramér--Rao)')
        ax.axhline(3.841, color=RED, lw=0.7, ls='--'); ax.set_xlim(-3, 3); ax.set_ylim(0, 10)
        ax.set_xlabel(r'$(\ln F_y-\ln\hat F_y)/\mathrm{sd}_{\rm CR}$')
        ax.set_title({'BW n=2': r'(a) Bouc--Wen $n=2$', 'Dahl i=1': r'(b) Dahl $i=1$'}.get(law, law), loc='left')
    np.atleast_1d(axs)[0].set_ylabel(r'$\Delta\chi^2$ (profile)')
    for ax in np.atleast_1d(axs): ax.legend(frameon=False, loc='upper center', fontsize=6.5)
    f.tight_layout(); save(f, 'fig_profile_A')
