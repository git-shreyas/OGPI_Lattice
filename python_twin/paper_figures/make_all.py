"""Regenerate the 16 figures of the paper into paper_figures/out/ by running each figure script in its own process.
Run from python_twin/:  python paper_figures/make_all.py [--simulate]
--simulate is passed to fig03 and fig05, which then recompute their cached arrays with the model code instead of reading
paper_figures/data/. The thread variables below are set to 1 for the child processes unless they are already set."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCRIPTS = ['fig01_fig1_model.py', 'fig02_fig_tower_model.py', 'fig03_fig_tower3d_model.py', 'fig04_fig_schematic.py',
           'fig05_fig_loops.py', 'fig06_fig2_identifiability.py', 'fig07_fig3_maps_conditioning.py', 'fig08_fig_lintest.py',
           'fig09_fig_theory.py', 'fig10_fig6_closure.py', 'fig11_fig_laplace_B.py', 'fig12_fig7_softpinn.py',
           'fig13_fig_tower_ident.py', 'fig14_fig_tower_results_v1.py', 'fig15_fig_tower3d_results.py', 'fig16_fig_synthesis.py']
SIMULATE = {'fig03_fig_tower3d_model.py', 'fig05_fig_loops.py'}
env = dict(os.environ)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    env.setdefault(v, '1')
failed = []
for s in SCRIPTS:
    args = [sys.executable, os.path.join('paper_figures', s)] + (['--simulate'] if '--simulate' in sys.argv and s in SIMULATE else [])
    t0 = time.time(); r = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    print('%-34s %s  %.1f s' % (s, 'ok' if r.returncode == 0 else 'FAILED', time.time()-t0), flush=True)
    if r.returncode != 0: failed.append(s); print(r.stderr)
print('%d of %d figures written to paper_figures/out/' % (len(SCRIPTS)-len(failed), len(SCRIPTS)))
sys.exit(1 if failed else 0)
