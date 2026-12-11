"""Architecture and data flow of the operator-guided neural closure of Section 4.1 (as implemented in og_nn.py / run_o4.py)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
OUT = '../figures/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'dejavusans'})
INK, GREY, BLUE, RED, GRN, ORG, PUR = '#1d2733', '#8a96a3', '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#7b2cbf'
f = plt.figure(figsize=(16.5, 8.6)); ax = f.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 165); ax.set_ylim(0, 86)
def box(x, y, w, h, fc='#f6f8fb', ec='#c9d2dc', lw=1.0, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=%g' % r, fc=fc, ec=ec, lw=lw, zorder=1))
def arrow(x0, y0, x1, y1, c=INK, lw=1.3, ls='-', ms=10, cs='arc3'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw, ls=ls, connectionstyle=cs, zorder=3))
def T(x, y, s, **k): ax.text(x, y, s, ha=k.pop('ha', 'center'), va=k.pop('va', 'center'), zorder=5, **k)
def column(x, ys, col, r=0.75):
    for y in ys: ax.add_patch(Circle((x, y), r, fc='white', ec=col, lw=1.3, zorder=4))
T(82.5, 83.2, 'Operator-guided neural closure: a 25-weight network inside the exact operator', fontsize=13.5, weight='bold', color=INK)
# ---------------- (1) closure network ----------------
box(1.5, 27, 48, 51, ec=PUR); T(25.5, 75.5, '1  Closure network  $h_{\\mathbf{w}}(z,s)$', fontsize=11, weight='bold', color=PUR)
xin, xh, xo = 7, 17, 27; yin = [66, 58]; yh = np.linspace(70, 54, 6); yo = 62
column(xin, yin, PUR, r=0.9); column(xh, yh, PUR, r=0.8); column(xo, [yo], PUR, r=0.9)
for ya in yin:
    for yb in yh: ax.plot([xin+0.9, xh-0.8], [ya, yb], c='#d9c8ef', lw=0.6, zorder=2)
for ya in yh: ax.plot([xh+0.8, xo-0.9], [ya, yo], c='#d9c8ef', lw=0.6, zorder=2)
T(xin-2.6, 66, '$z$', fontsize=11, color=PUR); T(xin-2.6, 58, '$s$', fontsize=11, color=PUR); T(xo, yo-2.6, '$o$', fontsize=10, color=PUR)
T(xin, 52.3, 'hysteretic\nvariable, sign\nof slip rate', fontsize=6.6, color=GREY); T(xh, 51.0, '6 tanh', fontsize=7.4, color=PUR); T(xo, 57.0, 'linear', fontsize=7, color=PUR)
arrow(28.2, 62, 31.5, 62, c=PUR)
box(31.8, 55.6, 16.2, 12.8, fc='white', ec=PUR, r=0.6)
T(39.9, 66.2, 'structural wrapper', fontsize=7.4, weight='bold', color=PUR)
T(39.9, 61.6, r'$h_{\mathbf{w}}=(1-sz)\times$' '\n' r'$\exp\!\left(1.5\tanh\frac{z\,o}{1.5}\right)$', fontsize=8.0, color=INK)
T(39.9, 52.4, r'built in for every $\mathbf{w}$:' '\n' r'$h(0,s)=1$ (elastic start), $h\geq0$,' '\n' r'$h\to0$ as $z\to s$, $e^{\pm1.5}$ bounds;' '\n' r'$\mathbf{w}=\mathbf{0}$ gives Dahl $i=1$', fontsize=6.8, color=INK)
T(14, 47.6, r'weights: $\mathbf{W}_1$ (12) + $\mathbf{b}_1$ (6) + $\mathbf{w}_2$ (6) + $b_2$ (1) = 25', fontsize=7.0, color=GREY, ha='left')
# inset: learned rate factor
O = json.load(open('results_o4_main.json')); w = np.array([x for x in O if x['method'] == 'nn' and x['rho'] == 2.0 and x['seed'] == 0][0]['w'])
def hcl(w, z, s):
    o = w[24]+sum(w[18+k]*np.tanh(w[2*k]*z+w[2*k+1]*s+w[12+k]) for k in range(6)); return (1-s*z)*np.exp(1.5*np.tanh(z*o/1.5))
def hbw(z, s): return 1-z**2*(0.5*np.sign(s*z)+0.5)
ia = f.add_axes([0.04, 0.37, 0.245, 0.14]); z = np.linspace(-0.97, 0.97, 200)
for s, ls in ((1, '-'), (-1, '--')):
    ia.plot(z, hbw(z, s), c='k', lw=2.4, alpha=.3, ls=ls, label='true Bouc–Wen' if s == 1 else None)
    ia.plot(z, 1-s*z, c=ORG, lw=0.9, ls=ls, label=r'start ($\mathbf{w}=\mathbf{0}$: Dahl)' if s == 1 else None)
    ia.plot(z, hcl(w, z, s), c=PUR, lw=1.3, ls=ls, label=r'learned ($\rho=2$)' if s == 1 else None)
ia.set_xlabel('$z$', fontsize=7, labelpad=0); ia.set_ylabel('$h(z,s)$', fontsize=7, labelpad=1); ia.tick_params(labelsize=6); ia.set_ylim(-0.05, 2.05)
ia.legend(fontsize=5.8, loc='upper center', ncol=3, frameon=False); ia.set_title('learned rate factor (solid: loading, dashed: unloading)', fontsize=7, pad=2); ia.grid(alpha=.3)
# ---------------- (2) local joint operator ----------------
box(52.5, 27, 50, 51, ec=GRN); T(77.5, 75.5, '2  Exact local joint operator (each brace)', fontsize=10.6, weight='bold', color=GRN)
# bar-joint symbol
yb_ = 68.5; ax.plot([56, 59], [yb_, yb_], c=INK, lw=1.5); zz = np.linspace(59, 67, 9); ax.plot(zz, yb_+np.r_[0, [0.9, -0.9]*3, 0.9, 0][:9]*0.9, c=INK, lw=1.2)
ax.plot([67, 70], [yb_, yb_], c=INK, lw=1.5); ax.add_patch(Rectangle((70, yb_-1.6), 5, 3.2, fc='white', ec=GRN, lw=1.5, zorder=4)); T(72.5, yb_, '$h$', fontsize=8, color=GRN)
ax.plot([75, 78], [yb_, yb_], c=INK, lw=1.5); ax.plot([70, 75], [yb_-2.4, yb_-2.4], c=INK, lw=0.8)
for xx in (56, 78): ax.add_patch(Circle((xx, yb_), 0.6, fc=INK, ec=INK, zorder=5))
T(63, yb_+2.8, 'bar $k_b$', fontsize=7.2, color=INK); T(72.5, yb_+3.0, 'joint $(\\delta_j,z)$', fontsize=7.2, color=GRN)
T(90.5, yb_, r'elongation $\delta_e(\mathbf{u})$' '\n' r'from exact length', fontsize=7.2, color=INK)
T(77.5, 61.0, 'solve by Newton, sub-stepped so that $|\\Delta\\delta_j|\\leq0.3\\,\\delta_y$:', fontsize=7.4, color=INK)
T(77.5, 56.4, r'$R_1=k_b(\delta_e-\delta_j)-\alpha k_j\delta_j-(1-\alpha)F_y\,z=0$', fontsize=8.6, color=INK)
T(77.5, 52.4, r'$R_2=z-z_n-\frac{\Delta\delta_j}{\delta_y}\,h_{\mathbf{w}}(z,s)=0$', fontsize=8.6, color=INK)
T(77.5, 47.6, r'Jacobian uses the analytic $\partial h_{\mathbf{w}}/\partial z,\ \partial h_{\mathbf{w}}/\partial s$' '\n' r'(checked against finite differences to $4\times10^{-9}$)', fontsize=7.0, color=GREY)
box(57, 31, 41, 10.5, fc='white', ec=GRN, r=0.6); T(77.5, 39.0, 'returns', fontsize=7.4, weight='bold', color=GRN)
T(77.5, 34.4, r'member force $N_e$,  exact tangent $\partial N_e/\partial\delta_e$' '\n' r'updated states $(\delta_{j,e},z_e)$', fontsize=8, color=INK)
arrow(48.3, 62, 69.6, 66.0, c=PUR, cs='arc3,rad=-0.2'); T(57, 62.2, '$h_{\\mathbf{w}}$', fontsize=8, color=PUR)
# ---------------- (3) structural operator ----------------
box(105.5, 27, 58, 51, ec=BLUE); T(134.5, 75.5, '3  Exact structural operator and time stepping', fontsize=10.6, weight='bold', color=BLUE)
T(134.5, 69.0, r'assembly:  $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\!\top}\mathbf{N}$,   $\mathbf{K}_T=\mathbf{B}^{\!\top}\mathrm{diag}(\partial N_e/\partial\delta_e)\,\mathbf{B}+\sum_e\frac{N_e}{\ell_e}\mathbf{G}_e$', fontsize=8.4, color=INK)
T(134.5, 63.4, r'Newmark (average acceleration) + Newton on $\mathbf{u}$ at every time step:', fontsize=7.6, color=INK)
T(134.5, 59.2, r'$\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{f}(\mathbf{u},\mathbf{q})=-\mathbf{M}\mathbf{r}\,a_g(t)$', fontsize=10.5, color=BLUE)
T(134.5, 55.0, r'solved to $10^{-10}$ relative at each of the 6400 steps $\Rightarrow$ physics satisfied by construction', fontsize=7.2, color=GREY)
box(110, 31, 49, 18, fc='white', ec=BLUE, r=0.6); T(134.5, 46.6, 'nested loops in one simulation', fontsize=7.6, weight='bold', color=BLUE)
T(134.5, 38.6, 'time steps (6400)\n→ Newton iterations on $\\mathbf{u}$ (≈3)\n→ all 8 joints: local Newton, sub-steps\n→ closure $h_{\\mathbf{w}}$ and its derivatives', fontsize=7.4, color=INK, linespacing=1.45)
T(134.5, 28.6, r'output: accelerations at 5 sensors $\to$ decimation + FIR filter $\to\ \mathbf{y}^{\mathrm{sim}}$', fontsize=7.2, color=INK)
arrow(98.6, 36.2, 109.6, 40.0, c=GRN); arrow(109.6, 64.0, 98.6, 66.0, c=BLUE, cs='arc3,rad=0.2'); T(101.0, 71.6, '$\\delta_e(\\mathbf{u})$', fontsize=8, color=BLUE)
# ---------------- (4) identification loop ----------------
box(1.5, 2.0, 162, 21.5, fc='#eef2f7', ec='#c9d2dc'); T(24, 21.2, '4  Identification', fontsize=10.6, weight='bold', color=INK)
T(40, 14.5, r'$\mathcal{L}(\ln F_y,\mathbf{w})=\frac{1}{2}\sum_{i\in S}\|(\mathbf{y}_i^{\mathrm{sim}}-\mathbf{y}_i^{\mathrm{meas}})/\sigma\|^2+\frac{\lambda}{2}\|\mathbf{w}\|^2,\ \ \lambda=10^{-2}$', fontsize=10.5, color=INK)
T(40, 8.6, r'unknowns: $\ln F_y$ + 25 closure weights = 26 (no network for the response)', fontsize=8.3, color=INK)
T(40, 4.8, r'every evaluation of $\mathcal{L}$ is a full run of the exact operator', fontsize=8.0, color=GREY)
box(82, 5.5, 37, 12.5, fc='white', ec=INK, r=0.6); T(100.5, 14.6, 'Levenberg–Marquardt', fontsize=8.4, weight='bold', color=INK)
T(100.5, 9.9, 'Jacobian by forward differences:\n26 exact simulations per iteration;\n≤ 40 iterations (typically 28 ≈ 780 runs)', fontsize=7.3, color=INK)
box(124, 5.5, 37.5, 12.5, fc='white', ec=GRN, r=0.6); T(142.75, 14.6, 'result (lattice, $\\rho=2$, seed 0)', fontsize=8.2, weight='bold', color=GRN)
T(142.75, 9.8, r'cost at the noise floor; $\ln F_y$ error $4\times10^{-4}$;' '\n' r'held-out error $2.9\times10^{-3}$ (soft PINN: 0.6–1.0);' '\n' r'learned law: inset of panel 1', fontsize=7.3, color=INK)
arrow(74, 14.5, 81.6, 12.0); arrow(119.2, 11.7, 123.7, 11.7, c=GRN)
arrow(96, 18.2, 40, 27.3, c=GREY, ls='--', lw=1.2, cs='arc3,rad=0.08'); T(55, 21.0, r'update $(\ln F_y,\mathbf{w})$', fontsize=7.6, color=GREY)
arrow(134.5, 27.0, 108, 18.4, c=GREY, ls='--', lw=1.2, cs='arc3,rad=0.1'); T(127, 22.6, r'$\mathbf{y}^{\mathrm{sim}}$', fontsize=8, color=GREY)
f.savefig(OUT+'fig_closure_arch.pdf', bbox_inches='tight'); f.savefig(OUT+'fig_closure_arch.png', bbox_inches='tight', dpi=300); print('saved')
