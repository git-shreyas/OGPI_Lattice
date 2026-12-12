"""Supplementary Figure S5 (fig_closure_arch.pdf): architecture of the operator-guided neural closure. Panel 1 shows the
25-weight closure network h_w(z, s) with its structural wrapper and an inset of the learned rate factor of the lattice fit
at rho = 2, seed 0, against the true Bouc-Wen law and the Dahl starting point; panel 2 the exact local joint operator of
each brace; panel 3 the exact structural operator and Newmark time stepping; panel 4 the Levenberg-Marquardt
identification loop. Plot code from fig_closure_arch.py at journal size (472 pt wide canvas, 1 data unit = 1 pt; the four
numbered blocks stacked vertically, arrow routing and inset legend adapted to the page width).
Input: results_o4_main.json. Output: supp_figures/out/fig_closure_arch.pdf.
Run from python_twin/:  python supp_figures/figS05_fig_closure_arch.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
_mt.SHRINK_FACTOR = 0.8
OUTD = 'supp_figures/out/'; os.makedirs(OUTD, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6, 'savefig.dpi': 300})
INK, GREY, BLUE, RED, GRN, ORG, PUR = '#1d2733', '#8a96a3', '#1f5fa8', '#c0392b', '#2e7d32', '#e67e22', '#7b2cbf'
W, H = 472.0, 534.0                     # canvas in pt; y measured from the top via Y()
f = plt.figure(figsize=(W/72, H/72)); ax = f.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, W); ax.set_ylim(0, H)
def Y(yt): return H-yt
def box(x0, x1, t, b, fc='#f6f8fb', ec='#c9d2dc', lw=0.9, r=4):
    ax.add_patch(FancyBboxPatch((x0, Y(b)), x1-x0, b-t, boxstyle='round,pad=0.3,rounding_size=%g' % r, fc=fc, ec=ec, lw=lw, zorder=1))
def arrow(x0, y0, x1, y1, c=INK, lw=1.0, ls='-', ms=8, cs='arc3'):
    ax.add_patch(FancyArrowPatch((x0, Y(y0)), (x1, Y(y1)), arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw, ls=ls, connectionstyle=cs, zorder=3, shrinkA=0, shrinkB=0))
def T(x, yt, s, **k): ax.text(x, Y(yt), s, ha=k.pop('ha', 'center'), va=k.pop('va', 'center'), zorder=5, **k)
def column(x, yts, col, r=3.0):
    for yt in yts: ax.add_patch(Circle((x, Y(yt)), r, fc='white', ec=col, lw=1.0, zorder=4))
XL, XR = 6, 455                          # panel extent (right channel 458-472 carries the 'update' arrow)
XC = 0.5*(XL+XR)
T(XC, 9, 'Operator-guided neural closure: a 25-weight network inside the exact operator', fontsize=10, weight='bold', color=INK)
# ---------------- (1) closure network ----------------
box(XL, XR, 20, 170, ec=PUR); T(112, 30, '1  Closure network  $h_{\\mathbf{w}}(z,s)$', fontsize=9.5, weight='bold', color=PUR)
T(14, 43, r'weights: $\mathbf{W}_1$ (12) + $\mathbf{b}_1$ (6) + $\mathbf{w}_2$ (6) + $b_2$ (1) = 25', fontsize=8.2, color=GREY, ha='left')
xin, xh, xo = 40, 74, 106; yin = [64, 88]; yh = np.linspace(56, 96, 6); yo = 76
column(xin, yin, PUR, r=3.4); column(xh, yh, PUR, r=3.0); column(xo, [yo], PUR, r=3.4)
for ya in yin:
    for yb in yh: ax.plot([xin+3.4, xh-3.0], [Y(ya), Y(yb)], c='#d9c8ef', lw=0.5, zorder=2)
for ya in yh: ax.plot([xh+3.0, xo-3.4], [Y(ya), Y(yo)], c='#d9c8ef', lw=0.5, zorder=2)
T(xin-10, 64, '$z$', fontsize=9.5, color=PUR); T(xin-10, 88, '$s$', fontsize=9.5, color=PUR); T(xo, yo+10, '$o$', fontsize=9, color=PUR)
T(35, 115, 'hysteretic\nvariable, sign\nof slip rate', fontsize=7.6, color=GREY); T(xh, 107, '6 tanh', fontsize=7.6, color=PUR); T(xo, yo+20, 'linear', fontsize=7.6, color=PUR)
arrow(xo+3.6, yo, 119, yo, c=PUR)
box(120, 216, 56, 98, fc='white', ec=PUR, r=2.5)
T(168, 64, 'structural wrapper', fontsize=7.6, weight='bold', color=PUR)
T(168, 82, r'$h_{\mathbf{w}}=(1-sz)\times$' '\n' r'$\exp\!\left(1.5\tanh\frac{z\,o}{1.5}\right)$', fontsize=8.5, color=INK)
T(168, 102, r'built in for every $\mathbf{w}$:' '\n' r'$h(0,s)=1$ (elastic start), $h\geq0$,' '\n' r'$h\to0$ as $z\to s$, $e^{\pm1.5}$ bounds;' '\n' r'$\mathbf{w}=\mathbf{0}$ gives Dahl $i=1$', fontsize=8.2, color=INK, va='top')
# inset: learned rate factor
O = json.load(open('results_o4_main.json')); w = np.array([x for x in O if x['method'] == 'nn' and x['rho'] == 2.0 and x['seed'] == 0][0]['w'])
def hcl(w, z, s):
    o = w[24]+sum(w[18+k]*np.tanh(w[2*k]*z+w[2*k+1]*s+w[12+k]) for k in range(6)); return (1-s*z)*np.exp(1.5*np.tanh(z*o/1.5))
def hbw(z, s): return 1-z**2*(0.5*np.sign(s*z)+0.5)
ax0, ax1, at, ab = 258, 446, 64, 136                 # inset axes box in pt (x left/right, y top/bottom from the top)
ia = f.add_axes([ax0/W, Y(ab)/H, (ax1-ax0)/W, (ab-at)/H]); z = np.linspace(-0.97, 0.97, 200)
for s, ls in ((1, '-'), (-1, '--')):
    ia.plot(z, hbw(z, s), c='k', lw=2.2, alpha=.3, ls=ls, label='true Bouc–Wen' if s == 1 else None)
    ia.plot(z, 1-s*z, c=ORG, lw=0.9, ls=ls, label=r'start ($\mathbf{w}=\mathbf{0}$: Dahl)' if s == 1 else None)
    ia.plot(z, hcl(w, z, s), c=PUR, lw=1.2, ls=ls, label=r'learned ($\rho=2$)' if s == 1 else None)
ia.set_xlabel('$z$', fontsize=8, labelpad=0.5); ia.set_ylabel('$h(z,s)$', fontsize=8, labelpad=1.5); ia.tick_params(labelsize=7.6, pad=1.5, length=2.5); ia.set_ylim(-0.05, 2.05); ia.set_yticks([0, 0.5, 1, 1.5, 2])
ia.legend(fontsize=7.6, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.2, borderaxespad=0.2, labelspacing=0.25)
ia.grid(alpha=.3)
T(0.5*(ax0+ax1)-4, 30, 'learned rate factor (solid: loading, dashed: unloading)', fontsize=7.6, color=INK)
# ---------------- (2) local joint operator ----------------
box(XL, XR, 178, 280, ec=GRN); T(262, 188, '2  Exact local joint operator (each brace)', fontsize=9.5, weight='bold', color=GRN)
yb_ = 220; ax.plot([16, 28], [Y(yb_)]*2, c=INK, lw=1.2); zz = np.linspace(28, 68, 9); ax.plot(zz, Y(yb_)+np.r_[0, [3.2, -3.2]*3, 3.2, 0][:9]*1.0, c=INK, lw=1.0)
ax.plot([68, 84], [Y(yb_)]*2, c=INK, lw=1.2); ax.add_patch(Rectangle((84, Y(yb_)-6), 26, 12, fc='white', ec=GRN, lw=1.2, zorder=4)); T(97, yb_, '$h$', fontsize=8.5, color=GRN)
ax.plot([110, 122], [Y(yb_)]*2, c=INK, lw=1.2); ax.plot([84, 110], [Y(yb_+9)]*2, c=INK, lw=0.7)
for xx in (16, 122): ax.add_patch(Circle((xx, Y(yb_)), 2.4, fc=INK, ec=INK, zorder=5))
T(48, yb_-12, 'bar $k_b$', fontsize=8.2, color=INK); T(97, yb_-13, 'joint $(\\delta_j,z)$', fontsize=8.2, color=GRN)
T(205, yb_+3, r'elongation $\delta_e(\mathbf{u})$' '\n' r'from exact length', fontsize=8.2, color=INK)
XE = 344
T(XE, 203, 'solve by Newton, sub-stepped so that $|\\Delta\\delta_j|\\leq0.3\\,\\delta_y$:', fontsize=8.2, color=INK)
T(XE, 219, r'$R_1=k_b(\delta_e-\delta_j)-\alpha k_j\delta_j-(1-\alpha)F_y\,z=0$', fontsize=9, color=INK)
T(XE, 238, r'$R_2=z-z_n-\dfrac{\Delta\delta_j}{\delta_y}\,h_{\mathbf{w}}(z,s)=0$', fontsize=9, color=INK)
T(XE, 264, r'Jacobian uses the analytic $\partial h_{\mathbf{w}}/\partial z,\ \partial h_{\mathbf{w}}/\partial s$' '\n' r'(checked against finite differences to $4\times10^{-9}$)', fontsize=8.2, color=GREY)
box(12, 190, 238, 274, fc='white', ec=GRN, r=2.5); T(101, 245, 'returns', fontsize=7.6, weight='bold', color=GRN)
T(101, 261, r'member force $N_e$,  exact tangent $\partial N_e/\partial\delta_e$' '\n' r'updated states $(\delta_{j,e},z_e)$', fontsize=8.2, color=INK)
arrow(152, 145, 97, 199, c=PUR, cs='arc3,rad=-0.15'); T(148, 162, '$h_{\\mathbf{w}}$', fontsize=8.5, color=PUR, ha='left')
# ---------------- (3) structural operator ----------------
box(XL, XR, 288, 398, ec=BLUE)
XS = 320
T(XS, 298, '3  Exact structural operator and time stepping', fontsize=9.5, weight='bold', color=BLUE)
T(XS, 317, r'assembly:  $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\!\top}\mathbf{N}$,   $\mathbf{K}_T=\mathbf{B}^{\!\top}\mathrm{diag}(\partial N_e/\partial\delta_e)\,\mathbf{B}+\sum_e\dfrac{N_e}{\ell_e}\mathbf{G}_e$', fontsize=8.5, color=INK)
T(XS, 337, r'Newmark (average acceleration) + Newton on $\mathbf{u}$ at every time step:', fontsize=7.6, color=INK)
T(XS, 351, r'$\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{f}(\mathbf{u},\mathbf{q})=-\mathbf{M}\mathbf{r}\,a_g(t)$', fontsize=10, color=BLUE)
T(XS, 370, r'solved to $10^{-10}$ relative at each of the 6400 steps $\Rightarrow$' '\n' r'physics satisfied by construction', fontsize=8.2, color=GREY)
box(12, 178, 298, 374, fc='white', ec=BLUE, r=2.5); T(95, 307, 'nested loops in one simulation', fontsize=7.6, weight='bold', color=BLUE)
T(95, 340, 'time steps (6400)\n→ Newton iterations on $\\mathbf{u}$ (≈3)\n→ all 8 joints: local Newton, sub-steps\n→ closure $h_{\\mathbf{w}}$ and its derivatives', fontsize=8.2, color=INK, linespacing=1.45)
T(296, 389, r'output: accelerations at 5 sensors $\to$ decimation + FIR filter $\to\ \mathbf{y}^{\mathrm{sim}}$', fontsize=8.2, color=INK)
arrow(95, 275, 95, 297.5, c=GRN)
arrow(192, 293, 199, 233, c=BLUE, cs='arc3,rad=0.1'); T(205, 260, '$\\delta_e(\\mathbf{u})$', fontsize=8.5, color=BLUE, ha='left')
# ---------------- (4) identification loop ----------------
box(XL, XR, 412, 530, fc='#eef2f7', ec='#c9d2dc'); T(14, 424, '4  Identification', fontsize=9.5, weight='bold', color=INK, ha='left')
XI = 138
T(XI, 448, r'$\mathcal{L}(\ln F_y,\mathbf{w})=\frac{1}{2}\sum_{i\in S}\|(\mathbf{y}_i^{\mathrm{sim}}-\mathbf{y}_i^{\mathrm{meas}})/\sigma\|^2+\frac{\lambda}{2}\|\mathbf{w}\|^2,\ \ \lambda=10^{-2}$', fontsize=9, color=INK)
T(XI, 478, r'unknowns: $\ln F_y$ + 25 closure weights = 26' '\n' r'(no network for the response)', fontsize=8.5, color=INK)
T(XI, 506, r'every evaluation of $\mathcal{L}$ is a full run of the exact operator', fontsize=7.6, color=GREY)
box(280, 446, 420, 466, fc='white', ec=INK, r=2.5); T(363, 429, 'Levenberg–Marquardt', fontsize=8, weight='bold', color=INK)
T(363, 450, 'Jacobian by forward differences:\n26 exact simulations per iteration;\n≤ 40 iterations (typically 28 ≈ 780 runs)', fontsize=7.6, color=INK)
box(250, 450, 478, 526, fc='white', ec=GRN, r=2.5); T(350, 487, 'result (lattice, $\\rho=2$, seed 0)', fontsize=8, weight='bold', color=GRN)
T(350, 508, r'cost at the noise floor; $\ln F_y$ error $4\times10^{-4}$;' '\n' r'held-out error $2.9\times10^{-3}$ (soft PINN: 0.6–1.0);' '\n' r'learned law: inset of panel 1', fontsize=8.2, color=INK)
arrow(268, 448, 279.5, 446); arrow(363, 466.5, 363, 477.5, c=GRN)
# feedback loops: y_sim (panel 3 -> LM) and update (LM -> panel 1, via the right-hand channel)
arrow(430, 396, 430, 419.5, c=GREY, ls='--', lw=1.0); T(435, 405, r'$\mathbf{y}^{\mathrm{sim}}$', fontsize=8.5, color=GREY, ha='left')
XCH = 461
ax.plot([446.5, XCH, XCH], [Y(436), Y(436), Y(100)], c=GREY, ls='--', lw=1.0, zorder=3)
arrow(XCH, 100, XR+0.5, 100, c=GREY, ls='-', lw=1.0)
T(XCH+8, 286, r'update $(\ln F_y,\mathbf{w})$', fontsize=8.2, color=GREY, rotation=90)
f.savefig(OUTD+'fig_closure_arch.pdf', bbox_inches='tight', pad_inches=0.02)
print('saved fig_closure_arch')
