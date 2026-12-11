"""Method schematic (Fig. 2), standalone copy of the block in paper_figs2.py; texts updated in the round-4 revision (8 Dec 2026).
Run from python_twin/:  python fig_schematic.py"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = '../figures/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.2, 'savefig.dpi': 300})
def save(f, n): f.savefig(OUT+n+'.pdf', bbox_inches='tight'); f.savefig(OUT+n+'.png', bbox_inches='tight'); plt.close(f)

f, a = plt.subplots(figsize=(7.4, 4.0)); a.axis('off'); a.set_xlim(0, 20); a.set_ylim(0, 11)
def box(x, y, w, h, txt, fc, ec='0.3', fs=7.6):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12', fc=fc, ec=ec, lw=1)); a.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, c='0.3'): a.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=c, lw=1.1))
a.text(4.9, 10.5, 'Operator-guided closure (this work)', ha='center', fontsize=9, weight='bold', color='C0')
a.text(15.1, 10.5, 'Soft-penalty PINN (baseline)', ha='center', fontsize=9, weight='bold', color='C3')
box(0.6, 8.3, 8.6, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights $\mathbf{w}$', '#e8f1fa')
box(0.6, 5.2, 8.6, 2.5, 'exact operator at every evaluation:\nNewmark + Newton on equations of motion\n'+r'assembly $\mathbf{f}=\mathbf{B}(\mathbf{u})^{\top}\mathbf{N}$, joint solve with $h_{\mathbf{w}}(z,s)$'+'\n(discretised equations satisfied)', '#e8f1fa')
box(0.6, 2.9, 8.6, 1.6, 'simulated accelerations → same filter\n'+r'output error vs. 5 measured channels', '#e8f1fa')
box(0.6, 0.6, 8.6, 1.5, 'Levenberg–Marquardt, ≤40 iterations\n(26 unknowns, ~1 min)', '#e8f1fa')
arr(4.9, 8.3, 4.9, 7.75); arr(4.9, 5.2, 4.9, 4.55); arr(4.9, 2.9, 4.9, 2.15)
box(10.8, 8.3, 8.6, 1.4, r'unknowns: $\ln F_y$ + 25 closure weights'+'\n'+r'+ network weights $\phi$', '#fbeaea')
box(10.8, 5.2, 8.6, 2.5, r'network $t\mapsto(\mathbf{u},\boldsymbol{\delta}_j,\mathbf{z})$'+'\nautodiff derivatives at collocation points\npenalties: EOM, force balance, rate law\n(equations only penalised)', '#fbeaea')
box(10.8, 2.9, 8.6, 1.6, 'data misfit on filtered network\naccelerations (same 5 channels)', '#fbeaea')
box(10.8, 0.6, 8.6, 1.5, 'Adam (20 000), causal or adaptive\nweights, L-BFGS (8 min–2 h);\n'+r'learned $(F_y,\mathbf{w})$ re-simulated', '#fbeaea')
arr(15.1, 8.3, 15.1, 7.75, 'C3'); arr(15.1, 5.2, 15.1, 4.55, 'C3'); arr(15.1, 2.9, 15.1, 2.15, 'C3')
a.text(4.9, 0.05, r'$\rho=2$: held-out error $3.0\times10^{-3}$, $F_y$ recovered', ha='center', va='top', fontsize=7.0, color='C0')
a.text(15.1, 0.05, r'$\rho=2$, rate residual in units of $z$: held-out error 0.5–1.0,'+'\n'+r'$F_y$ 2–100$\times$ too large. In force units: $F_y$ within 2.3%'+'\n'+'if the law is given; an unknown law is not learned',
       ha='center', va='top', fontsize=7.0, color='C3')
save(f, 'fig_schematic')
