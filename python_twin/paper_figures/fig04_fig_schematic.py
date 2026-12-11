"""Figure 4 of the paper (fig_schematic.pdf): operator-guided closure and soft-penalty PINN side by side.
Drawing code from fig_schematic.py at journal size (6.5 in wide, text >= 9 pt). Inputs: none; the numbers in the two
bottom notes are written into the script, as in fig_schematic.py.
Output: paper_figures/out/fig_schematic.pdf.
Run from python_twin/:  python paper_figures/fig04_fig_schematic.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = 'paper_figures/out/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8.5, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(f)
FB, FT, FN = 9.0, 10.5, 9.0      # box text, column titles, bottom notes
f = plt.figure(figsize=(6.36, 4.62)); a = f.add_axes([0, 0, 1, 1]); a.axis('off'); a.set_xlim(0.15, 19.85); a.set_ylim(-1.98, 10.95)
def box(x, y, w, h, txt, fc, ec='0.3', fs=FB):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12', fc=fc, ec=ec, lw=1)); a.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, c='0.3'): a.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=c, lw=1.1))
a.text(4.95, 10.5, 'Operator-guided closure (this work)', ha='center', fontsize=FT, weight='bold', color='C0')
a.text(14.95, 10.5, 'Soft-penalty PINN (baseline)', ha='center', fontsize=FT, weight='bold', color='C3')
box(0.3, 8.3, 9.3, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights $\mathbf{w}$', '#e8f1fa')
box(0.3, 5.0, 9.3, 2.7, 'exact operator at every evaluation:\nNewmark + Newton on equations of motion\n'+r'assembly $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\top}\mathbf{N}$, joint solve with $h_{\mathbf{w}}(z,s)$'+'\n(discretised equations satisfied)', '#e8f1fa')
box(0.3, 2.6, 9.3, 1.7, 'simulated accelerations → same filter\n'+r'output error vs. 5 measured channels', '#e8f1fa')
box(0.3, 0.1, 9.3, 1.8, 'Levenberg–Marquardt, ≤40 iterations\n(26 unknowns, ~1 min)', '#e8f1fa')
arr(4.95, 8.3, 4.95, 7.85); arr(4.95, 5.0, 4.95, 4.45); arr(4.95, 2.6, 4.95, 2.05)
box(10.3, 8.3, 9.3, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights'+'\n'+r'+ network weights $\phi$', '#fbeaea')
box(10.3, 5.0, 9.3, 2.7, r'network $t\mapsto(\mathbf{u},\boldsymbol{\delta}_j,\mathbf{z})$'+'\nautodiff derivatives at collocation points\npenalties: EOM, force balance, rate law\n(equations only penalised)', '#fbeaea')
box(10.3, 2.6, 9.3, 1.7, 'data misfit on filtered network\naccelerations (same 5 channels)', '#fbeaea')
box(10.3, 0.1, 9.3, 1.8, 'Adam (20 000), causal or adaptive\nweights, L-BFGS (8 min–2 h);\n'+r'learned $(F_y,\mathbf{w})$ re-simulated', '#fbeaea')
arr(14.95, 8.3, 14.95, 7.85, 'C3'); arr(14.95, 5.0, 14.95, 4.45, 'C3'); arr(14.95, 2.6, 14.95, 2.05, 'C3')
a.text(4.95, -0.35, r'$\rho=2$: held-out error $3.0\times10^{-3}$, $F_y$ recovered', ha='center', va='top', fontsize=FN, color='C0')
a.text(14.95, -0.35, r'$\rho=2$, rate residual in units of $z$: held-out error 0.5–1.0,'+'\n'+r'$F_y$ 2–100$\times$ too large. In force units: $F_y$ within 2.3%'+'\n'+'if the law is given; an unknown law is not learned',
       ha='center', va='top', fontsize=FN, color='C3')
save(f, 'fig_schematic')
print('saved fig_schematic')
