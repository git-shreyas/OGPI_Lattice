"""Tower response figure: brace hysteresis loops, dissipated energy per panel, equivalent linear frequency and damping,
and top displacement against the monolithic (never-slipping) tower."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import og_exp_tower as ex
from og_nn import *
from og_tower import LEVELS
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
M = ex.M; DT = ex.CFG['dt_fit']; T = ex.CFG['T']; ALL = np.arange(M['ndof']); LAW = np.array([2.0])
kb, kj, Fy, xi = params_from_theta(M, THETA_NOM); dy = Fy/kj
def recon(theta, rho):
    A = ex.amplitude(rho); Y, _, _, t, ag = simulate(M, theta, DT, T, A, ALL, nbw=LAW)
    a = Y-ag[None, :]*M['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
    for n in range(a.shape[1]-1):
        v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
    return t, u
def elong(u, e):
    i, j = M['conn'][e]; g = lambda n, c: u[M['dofmap'][n, c]] if M['dofmap'][n, c] >= 0 else 0.0*u[0]
    vx = M['X'][j, 0]+g(j, 0)-M['X'][i, 0]-g(i, 0); vy = M['X'][j, 1]+g(j, 1)-M['X'][i, 1]-g(i, 1)
    return np.hypot(vx, vy)-M['L0'][e]
def joint_hist(EL, e):
    dj = z = dprev = 0.0; N = np.zeros_like(EL); DJ = np.zeros_like(EL)
    for k, d in enumerate(EL):
        n_, _, dj, z = joint_local(d, dprev, dj, z, kb[e], kj[e], Fy, ALPHA, LAW); dprev = d; N[k] = n_; DJ[k] = dj
    return N, DJ
BR = {'waist diagonal (16.5–21 m)': 24+2*4, 'base diagonal (0–4 m)': 24+2*0, 'top-hamper diagonal (27–30 m)': 24+2*7}
RHO_L = [0.5, 2.0, 5.0]; CR = {0.5: '#8e44ad', 1.0: '#16a085', 2.0: '#1f5fa8', 5.0: '#c0392b'}
U = {rho: recon(THETA_NOM, rho) for rho in [0.5, 1.0, 2.0, 5.0]}
thl = THETA_NOM.copy(); thl[3] = np.log(1e7); U_lin = recon(thl, 2.0)
f = plt.figure(figsize=(14.5, 7.4)); gs = f.add_gridspec(2, 3, hspace=0.42, wspace=0.48)
for q, (lab, e) in enumerate(BR.items()):
    ax = f.add_subplot(gs[0, q])
    for rho in RHO_L[::-1]:
        t, u = U[rho]; N, DJ = joint_hist(elong(u, e), e); ax.plot(DJ/dy[e], N/Fy, c=CR[rho], lw=0.9 if rho > 0.5 else 1.6, label=r'$\rho=%g$' % rho, zorder=3 if rho == 0.5 else 2)
    ax.axhline(0, c='0.7', lw=0.6); ax.axvline(0, c='0.7', lw=0.6)
    ax.set_xlabel(r'joint slip $\delta_j/\delta_y$'); ax.set_ylabel(r'brace force $N/F_y$'); ax.set_title('(%s) %s' % ('abc'[q], lab)); ax.legend(loc='lower right'); ax.grid(alpha=.3)
# (d) dissipated energy per panel
ax = f.add_subplot(gs[1, 0]); nl = len(LEVELS)-1; yc = np.array([(LEVELS[l]+LEVELS[l+1])/2 for l in range(nl)]); w = 0.8
for k, rho in enumerate([1.0, 2.0, 5.0]):
    t, u = U[rho]; Ep = np.zeros(nl)
    for l in range(nl):
        for e in (24+2*l, 25+2*l, 16+l):
            N, DJ = joint_hist(elong(u, e), e); Ep[l] += np.sum(0.5*(N[1:]+N[:-1])*np.diff(DJ))
    ax.barh(yc+(k-1)*w, np.maximum(Ep, 1e-3), height=w, color=CR[rho], label=r'$\rho=%g$' % rho)
    print('rho', rho, 'panel energies [J]', np.round(Ep, 2))
ax.set_yticks(yc); ax.set_yticklabels(['%.1f–%.1f' % (LEVELS[l], LEVELS[l+1]) for l in range(nl)], fontsize=7)
ax.set_xscale('log'); ax.set_xlim(1e-2, 5e3); ax.set_xlabel('energy dissipated in the joints of the panel [J]'); ax.set_ylabel('bracing panel [m]'); ax.set_title('(d) Where the energy is dissipated'); ax.legend(loc='lower right'); ax.grid(alpha=.3, axis='x')
# (e) equivalent linear frequency and damping from the linearity-test fits
ax = f.add_subplot(gs[1, 1]); ax2 = ax.twinx(); R = json.load(open('lintest_tower.json')); RH = sorted(set(x['rho'] for x in R))
COL = {2.0: '#1f5fa8', 4.0: '#7b2cbf', -1.0: '#e67e22'}; LB = {2.0: r'Bouc–Wen $m=2$', 4.0: r'Bouc–Wen $m=4$', -1.0: r'Dahl $m=1$'}
for law in (2.0, 4.0, -1.0):
    fr, zt = [], []
    for rho in RH:
        th = np.array(np.median([x['theta'] for x in R if x['law'] == law and x['rho'] == rho], axis=0))
        k1, k2, F1, x1 = params_from_theta(M, th)
        K = init_tangent(M['X'], M['conn'], M['dofmap'], M['L0'], k1, M['isj'], k2, F1, ALPHA, LAW, M['ndof'])
        fr.append(rayleigh(K, M['M'], x1)[1][0]); zt.append(100*x1)
    ax.semilogx(RH, fr, 'o-', c=COL[law], ms=3.5, label=LB[law]); ax2.semilogx(RH, zt, 's--', c=COL[law], ms=3, alpha=.7)
ax.set_xlabel(r'activation ratio $\rho$'); ax.set_ylabel('equivalent first frequency [Hz] (solid)'); ax2.set_ylabel('equivalent damping ratio [%] (dashed)')
ax.set_title('(e) Best linear model: softening and damping'); ax.legend(loc='center left', fontsize=6.8); ax.grid(alpha=.3, which='both')
# (f) top displacement, rho = 2
ax = f.add_subplot(gs[1, 2]); top = ex.xdof(M, 2*8+1); t, u = U[2.0]
ax.plot(t, 1e3*U_lin[1][top], c='0.55', lw=1.0, label='monolithic tower (joints never slip)')
ax.plot(t, 1e3*u[top], c='#1f5fa8', lw=1.0, label='tower with slip joints')
ax.set_xlabel('time [s]'); ax.set_ylabel('top displacement [mm]'); ax.set_title(r'(f) Top of the tower, $\rho=2$'); ax.legend(fontsize=6.8, loc='upper left'); ax.grid(alpha=.3)
f.savefig(OUT+'fig_tower_response.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_tower_response.png', bbox_inches='tight')
print('peak top displacement rho=2: slip %.1f mm, monolithic %.1f mm' % (1e3*np.abs(u[top]).max(), 1e3*np.abs(U_lin[1][top]).max()))
print('saved')
