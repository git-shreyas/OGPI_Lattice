"""Architecture and data flow of the soft-penalty PINN of Section 4.2 (as implemented in pinn_soft.py / pinn_causal.py)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
OUT = '../figures/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'dejavusans'})
INK, GREY, BLUE, RED, GRN, ORG, PUR = '#1d2733', '#8a96a3', '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#7b2cbf'
f = plt.figure(figsize=(16.5, 8.6)); ax = f.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 165); ax.set_ylim(0, 86)
def box(x, y, w, h, fc='#f6f8fb', ec='#c9d2dc', lw=1.0, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=%g' % r, fc=fc, ec=ec, lw=lw, zorder=1))
def arrow(x0, y0, x1, y1, c=INK, lw=1.3, ls='-', ms=10, cs='arc3'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw, ls=ls, connectionstyle=cs, zorder=3))
def T(x, y, s, **k): ax.text(x, y, s, ha=k.pop('ha', 'center'), va=k.pop('va', 'center'), zorder=5, **k)
def column(x, ys, col, r=0.75, ellipsis=None):
    for y in ys: ax.add_patch(Circle((x, y), r, fc='white', ec=col, lw=1.3, zorder=4))
    if ellipsis: T(x, ellipsis, r'$\vdots$', fontsize=11, color=col)
T(82.5, 83.2, 'Soft-penalty PINN: network, derivatives, physics penalties and training loop', fontsize=13.5, weight='bold', color=INK)
# ---------------- (1) network ----------------
box(1.5, 27, 60, 51); T(31.5, 75.5, '1  Network  $t\\mapsto(\\mathbf{u},\\boldsymbol{\\delta}_j,\\mathbf{z})$', fontsize=11, weight='bold', color=INK)
T(5.0, 50, '$t$', fontsize=15, color=INK); arrow(6.6, 50, 9.2, 50)
box(9.5, 32, 10.5, 36, fc='white', ec=ORG); T(14.75, 65.6, 'Fourier\nfeatures', fontsize=8.2, color=ORG, weight='bold')
for k, y in enumerate(np.linspace(60.5, 39.5, 6)):
    tt = np.linspace(0, 1, 60); fq = [1, 2, 4, 1, 2, 4][k]; g = np.sin if k < 3 else np.cos
    ax.plot(10.6+8.3*tt, y+1.1*g(2*np.pi*fq*tt), c=ORG, lw=0.9, zorder=5)
T(14.75, 35.3, r'$\sin,\cos(2\pi f_k t)$' '\n' r'$f_k$: 40 freqs, 0.3–30 Hz' '\n' r'$+\;t/T$  → 81 inputs', fontsize=6.8, color=INK)
xs = [24, 33, 42, 51]; ysh = np.linspace(64, 36, 8)
column(xs[0], np.r_[np.linspace(64, 52, 4), np.linspace(44, 36, 3)], ORG, ellipsis=48)
for x in xs[1:]: column(x, np.r_[np.linspace(64, 52, 4), np.linspace(44, 36, 3)], BLUE, ellipsis=48)
for i in range(3):
    for ya in np.r_[np.linspace(64, 52, 4), np.linspace(44, 36, 3)]:
        for yb in np.r_[np.linspace(64, 52, 4), np.linspace(44, 36, 3)]:
            ax.plot([xs[i]+0.75, xs[i+1]-0.75], [ya, yb], c='#c9d2dc', lw=0.35, zorder=2)
arrow(20.3, 50, 23, 50, lw=1.0)
T(24, 31.5, '81', fontsize=8, color=ORG); [T(x, 31.5, '96\ntanh', fontsize=7.6, color=BLUE) for x in xs[1:]]
# output layer, grouped
yo = {'u': np.linspace(66, 58, 4), 'd': np.linspace(52, 46, 3), 'z': np.linspace(40, 34, 3)}; xo = 58
cols = {'u': BLUE, 'd': GRN, 'z': PUR}
for k, ys in yo.items():
    column(xo, ys, cols[k], r=0.75)
    for ya in np.r_[np.linspace(64, 52, 4), np.linspace(44, 36, 3)]:
        for yb in ys: ax.plot([xs[-1]+0.75, xo-0.75], [ya, yb], c='#c9d2dc', lw=0.35, zorder=2)
T(xo, 70.2, '28 outputs', fontsize=7.6, color=INK)
T(xo+1.0, 56.0, '12', fontsize=7, color=BLUE, ha='left'); T(xo+1.0, 44.3, '8', fontsize=7, color=GRN, ha='left'); T(xo+1.0, 32.3, '8', fontsize=7, color=PUR, ha='left')
T(31.5, 29.0, r'29 212 network weights $\boldsymbol{\vartheta}$  (81$\times$96, 96$\times$96, 96$\times$96, 96$\times$28 + biases)', fontsize=7.6, color=GREY)
# ---------------- (2) hard initial conditions + autodiff ----------------
box(64.5, 27, 30, 51); T(79.5, 75.5, '2  Exact initial conditions\nand derivatives', fontsize=10.2, weight='bold', color=INK)
T(79.5, 66.5, r'$\psi(t)=\tanh^2(t/0.25\,\mathrm{s})$', fontsize=9, color=INK)
T(79.5, 61.8, r'$\mathbf{u}=u_s\,\psi\,\hat{\mathbf{u}},\quad\boldsymbol{\delta}_j=\delta_s\,\psi\,\hat{\boldsymbol{\delta}},\quad\mathbf{z}=\sqrt{\psi}\,\hat{\mathbf{z}}$', fontsize=8.4, color=INK)
T(79.5, 57.6, r'$\Rightarrow\ \mathbf{u}=\dot{\mathbf{u}}=\mathbf{0},\ \boldsymbol{\delta}_j=\mathbf{0},\ \mathbf{z}=\mathbf{0}$ at $t=0$, exactly', fontsize=7.6, color=GREY)
box(67.5, 31, 24, 22, fc='white', ec=INK, r=0.8); T(79.5, 50.5, 'automatic differentiation in $t$', fontsize=8.2, weight='bold', color=INK)
T(79.5, 46.2, r'(forward mode, exact)', fontsize=7.2, color=GREY)
for i, (s_, c) in enumerate(((r'$\mathbf{u},\ \dot{\mathbf{u}},\ \ddot{\mathbf{u}}$', BLUE), (r'$\boldsymbol{\delta}_j,\ \dot{\boldsymbol{\delta}}_j$', GRN), (r'$\mathbf{z},\ \dot{\mathbf{z}}$', PUR))):
    T(79.5, 41.5-4.2*i, s_, fontsize=10, color=c)
arrow(60.0, 50, 66.8, 50); arrow(60, 62, 66.8, 60.5, cs='arc3,rad=-0.1'); arrow(60, 37, 66.8, 40, cs='arc3,rad=0.1')
T(79.5, 28.8, 'at 2048 random collocation times\n(4096 fixed for L-BFGS) and at the 200 Hz data times', fontsize=6.8, color=GREY)
# ---------------- (3) physics penalties ----------------
box(97.5, 27, 66, 51); T(130.5, 75.5, '3  Equations enforced only as penalties (residuals)', fontsize=10.6, weight='bold', color=INK)
rows = [(68.0, BLUE, 'equation of motion', r'$r_{\mathrm{eom}}=\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{B}(\mathbf{u})^{\!\top}\mathbf{N}(\mathbf{u},\boldsymbol{\delta}_j)+\mathbf{M}\mathbf{r}\,a_g$'),
        (60.5, GRN, 'series force balance', r'$r_{\mathrm{bal}}=k_b(\delta_e-\delta_j)-\alpha k_j\delta_j-(1-\alpha)F_y\,z$'),
        (53.0, PUR, 'joint rate law', r'$r_{\mathrm{rate}}=\dot z-\frac{\dot\delta_j}{\delta_y}\,h_{\mathbf{w}}(z,\,\mathrm{sgn}\,\dot\delta_j)$'),
        (45.5, RED, 'data (5 sensors)', r'$r_{\mathrm{data}}=[\mathbf{W}_F(\ddot{\mathbf{u}}_S+\mathbf{r}_Sa_g)-\mathbf{y}_{\mathrm{meas}}]/\sigma$')]
for y, c, lab, eq in rows:
    box(100, y-2.9, 61, 5.8, fc='white', ec=c, r=0.6); T(102, y+1.3, lab, fontsize=7.4, color=c, weight='bold', ha='left'); T(102, y-1.1, eq, fontsize=8.8, color=INK, ha='left')
for y0, y1 in ((41.5, 66.5), (37.3, 59.0), (33.1, 51.5)): pass
arrow(91.8, 44, 99.6, 66.5, c=BLUE, lw=0.9, cs='arc3,rad=-0.15'); arrow(91.8, 40, 99.6, 59.5, c=GRN, lw=0.9, cs='arc3,rad=-0.1'); arrow(91.8, 36, 99.6, 52.2, c=PUR, lw=0.9, cs='arc3,rad=-0.05')
arrow(91.8, 42, 99.6, 45.0, c=RED, lw=0.9)
# closure sub-network inside the rate law
box(100, 29.5, 61, 11.5, fc='#fbf7ff', ec=PUR, r=0.6)
T(102, 39.2, r'closure $h_{\mathbf{w}}$ (25 weights, same as Sec. 4.1):', fontsize=7.4, color=PUR, weight='bold', ha='left')
cx = [106, 113, 120]; column(cx[0], [36.5, 32.5], PUR, r=0.6); column(cx[1], np.linspace(37.5, 31.5, 6), PUR, r=0.5); column(cx[2], [34.5], PUR, r=0.6)
for ya in (36.5, 32.5):
    for yb in np.linspace(37.5, 31.5, 6): ax.plot([cx[0]+0.6, cx[1]-0.5], [ya, yb], c='#d9c8ef', lw=0.5, zorder=2)
for ya in np.linspace(37.5, 31.5, 6): ax.plot([cx[1]+0.5, cx[2]-0.6], [ya, 34.5], c='#d9c8ef', lw=0.5, zorder=2)
T(103.8, 36.5, '$z$', fontsize=7.5, color=PUR); T(103.8, 32.5, '$s$', fontsize=7.5, color=PUR); T(120, 32.2, '$o$', fontsize=7.5, color=PUR)
T(141.5, 34.5, r'$h_{\mathbf{w}}=(1-sz)\,\exp\!(1.5\tanh(z\,o/1.5))$' '\n' r'$h_{\mathbf{w}}(0,s)=1,\;h\geq0,\;|z|\to1$ at slip', fontsize=8.0, color=INK)
T(124, 28.2, r'unknowns $\ln F_y,\mathbf{w}$; $\mathbf{M},\mathbf{C},k_b,k_j,\alpha$ as in the exact operator', fontsize=7.0, color=GREY)
# ---------------- (4) loss and training loop ----------------
box(1.5, 2.0, 162, 21.5, fc='#eef2f7', ec='#c9d2dc'); T(24, 21.2, '4  Loss and training', fontsize=10.6, weight='bold', color=INK)
T(43, 14.5, r'$\mathcal{L}=w_{\mathrm{eom}}\,\overline{r^2_{\mathrm{eom}}}+w_{\mathrm{bal}}\,\overline{r^2_{\mathrm{bal}}}+w_{\mathrm{rate}}\,\overline{r^2_{\mathrm{rate}}}+w_{\mathrm{data}}\,\overline{r^2_{\mathrm{data}}}$', fontsize=11.5, color=INK)
T(43, 9.2, r'causal variant: loss of time bin $b$ (of 32) weighted by $\exp\!(-\epsilon\sum_{b^\prime<b}\mathcal{L}_{b^\prime})$', fontsize=8.3, color=GREY)
T(43, 5.3, r'trainable: $\boldsymbol{\vartheta}$ (29 212) $+\ \ln F_y\ +\ \mathbf{w}$ (25)  =  29 238 unknowns', fontsize=8.3, color=INK)
box(90, 5.5, 30, 12.5, fc='white', ec=INK, r=0.6); T(105, 14.5, 'optimiser', fontsize=8.4, weight='bold', color=INK)
T(105, 10.3, 'Adam, 20 000 iterations\n($2\\times10^{-3}\\to10^{-4}$)\nthen L-BFGS, 5000 iterations', fontsize=7.4, color=INK)
box(124, 5.5, 37.5, 12.5, fc='white', ec=RED, r=0.6); T(142.75, 14.6, 'evaluation (as for the closure)', fontsize=8.2, weight='bold', color=RED)
T(142.75, 9.8, r'learned $(\ln F_y,\mathbf{w})$ inserted into the exact' '\n' r'operator; held-out error on new records.' '\n' r'Observed: $F_y$ drifts to 30–100$\times$, error 0.6–1.0', fontsize=7.3, color=INK)
arrow(82, 14.5, 89.6, 12.0); arrow(120.2, 11.7, 123.7, 11.7, c=RED)
# gradient feedback (dashed)
arrow(96, 18.2, 31.5, 27.3, c=GREY, ls='--', lw=1.2, cs='arc3,rad=0.08'); T(62, 21.0, r'$\nabla_{\boldsymbol{\vartheta}}\mathcal{L}$ (back-propagation)', fontsize=7.6, color=GREY)
arrow(114, 18.2, 155, 29.3, c=GREY, ls='--', lw=1.2, cs='arc3,rad=-0.12'); T(140, 22.4, r'$\nabla_{\ln F_y,\,\mathbf{w}}\mathcal{L}$', fontsize=7.6, color=GREY)
for y, c in ((68.0, BLUE), (60.5, GRN), (53.0, PUR), (45.5, RED)): pass
arrow(161.5, 45, 163.2, 23.8, c=INK, lw=1.0, cs='arc3,rad=-0.3')
f.savefig(OUT+'fig_pinn_arch.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_pinn_arch.png', bbox_inches='tight', dpi=300); print('saved')
