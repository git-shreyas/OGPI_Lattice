"""Regenerate the 12 figures of the Supplementary Material into supp_figures/out/, each in its own process.
Run from python_twin/:  python supp_figures/make_all.py
Figure S6 is a TikZ drawing and is built with pdflatex if it is on the PATH (otherwise it is reported as skipped).
The thread variables below are set to 1 for the child processes unless they are already set."""
import os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCRIPTS = ['figS01_fig5_supporting.py', 'figS02_fig4_mac.py', 'figS03_fig_mc_crlb.py', 'figS04_fig_profile_A.py',
           'figS05_fig_closure_arch.py', 'figS06_fig_pinn_eqs.tex', 'figS07_fig_timehist.py', 'figS08_fig_orbit_B.py',
           'figS09_fig_tower_response.py', 'figS10_fig_tower_info.py', 'figS11_fig_mechanism.py', 'figS12_fig_landscape.py']
OUTD = os.path.join('supp_figures', 'out')
env = dict(os.environ)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    env.setdefault(v, '1')
os.makedirs(os.path.join(ROOT, OUTD), exist_ok=True)
failed, skipped = [], []
for s in SCRIPTS:
    t0 = time.time()
    if s.endswith('.tex'):
        if shutil.which('pdflatex') is None:
            print('%-30s skipped (pdflatex not found)' % s, flush=True); skipped.append(s); continue
        args = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-jobname=fig_pinn_eqs', '-output-directory=' + OUTD,
                os.path.join('supp_figures', s)]
    else:
        args = [sys.executable, os.path.join('supp_figures', s)]
    r = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    if s.endswith('.tex'):
        for ext in ('.aux', '.log'):
            p = os.path.join(ROOT, OUTD, 'fig_pinn_eqs' + ext)
            if r.returncode == 0 and os.path.exists(p): os.remove(p)
    print('%-30s %s  %.1f s' % (s, 'ok' if r.returncode == 0 else 'FAILED', time.time()-t0), flush=True)
    if r.returncode != 0: failed.append(s); print(r.stderr or r.stdout[-2000:])
n = len(SCRIPTS) - len(failed) - len(skipped)
print('%d of %d figures written to supp_figures/out/%s' % (n, len(SCRIPTS), ' (%d skipped)' % len(skipped) if skipped else ''))
sys.exit(1 if failed else 0)
