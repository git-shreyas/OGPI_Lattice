"""Recomputes the input files in supp_figures/data/ that the Supplementary figures read and that are not stored elsewhere in
python_twin. Every file comes from unmodified repository code; this script only calls it and writes the result.

  e3   e3_results.json (Figure S1 (b), model-form bias). The task function of run_e3.py, unmodified, over its job list
       (rho in run_e3.RHOS = [0.75, 2] times kappa in run_e3.KB = [1e2, 1e3, 3e3, 1e4, 3e4]), in job order. A few minutes.
  e5   e5_results.json (Figure S1 (c), regime-guided staging). The task function of run_e5.py, unmodified, for the methods
       'simultaneous' and 'staged' and seeds 0 to NST-1 with the default NST = 30, in job order. Prints the number of
       successful fits (max |relative parameter error| < 0.05) per method. About 5 to 15 min.
  e6   e6_results.json (Figure S2 (a) and (c), MAC regime detection for Bouc-Wen n = 2). run_o2_dahl.work, unmodified,
       for the law exponent 2.0 (Bouc-Wen n = 2) and, as a check, -1.0 (Dahl i = 1) at the ten amplitude ratios
       run_o2_dahl.RHOS. work() returns the two dominant left singular vectors U of the deviatoric response
       D = Y(theta) - Y(F_y = 1e7) and dev = ||D||/||Y||. From these the subspace MAC (mean squared singular value of
       U_i^T U_j) and the exhaustive k = 3 medoid clustering of 1 - MAC are formed with the code of run_o2_dahl.py; this
       is the same computation as ogpi_run_E6.m. The file holds MAC, labels and dev for Bouc-Wen n = 2. The Dahl i = 1
       result is only printed: its MAC and labels are compared with o2_dahl.json, and its dev values are the ones
       written, rounded to two significant figures, in the plot code of Figure S2 (c). Under a minute.
  fim  fim_rho5.npy (Fisher information of the five-sensor layout at rho = 5, read by Figure S3). The CRLB code path of
       run_e2.py: og_exp.channel_info(THETA_NOM, og_exp.amplitude(5.0))[0][S5].sum(0) with S5 = [0, 4, 8, 10, 6]. The
       same call at rho = 0.5 and 2 is compared with the stored e1_F.npy (F1[0, 3] and F1[0, 7]) and the maximum
       relative difference is printed. Under a minute.

Run times are for 10 worker processes (e3, e5, e6) and grow when the machine is busy.
Without --save the files are written to supp_figures/out/data/, so that they can be compared with the stored copies;
with --save they overwrite supp_figures/data/. Results are written with json.dump / np.save without further processing.
Run from python_twin/ with the thread variables set to 1 (see the README):
    python supp_figures/make_data.py e3|e5|e6|fim [--save]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # python_twin/
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json, time, itertools

if __name__ == '__main__':
    import numpy as np, multiprocessing as mp
    args = sys.argv[1:]; save = '--save' in args; modes = [a for a in args if a != '--save']
    if len(modes) != 1 or modes[0] not in ('e3', 'e5', 'e6', 'fim'): sys.exit(__doc__)
    mode = modes[0]; sys.argv = sys.argv[:1]          # run_e5 reads sys.argv[1] at import (spawned children too)
    OUTD = 'supp_figures/data/' if save else 'supp_figures/out/data/'
    os.makedirs(OUTD, exist_ok=True); t0 = time.time()
    if mode == 'e3':
        import run_e3 as R
        jobs = [(r, k) for r in R.RHOS for k in R.KB]
        with mp.Pool(10) as p: res = p.map(R.task, jobs, chunksize=1)
        json.dump(res, open(OUTD+'e3_results.json', 'w'))
    elif mode == 'e5':
        import run_e5 as R
        jobs = [(m, s) for m in ('simultaneous', 'staged') for s in range(R.NST)]
        with mp.Pool(10) as p: res = p.map(R.task, jobs, chunksize=1)
        json.dump(res, open(OUTD+'e5_results.json', 'w'))
        for meth in ('simultaneous', 'staged'):
            E = np.array([r['err'] for r in res if r['method'] == meth]); print(meth, 'success', int((np.abs(E).max(1) < 0.05).sum()), '/', len(E))
    elif mode == 'e6':
        import run_o2_dahl as R
        RHOS = R.RHOS; n = len(RHOS); laws = [2.0, -1.0]
        with mp.Pool(10) as p: res = p.map(R.work, [(l, r) for l in laws for r in RHOS])
        out = {(law, rho): (U, dev) for law, rho, F, U, dev in res}; js = {}
        for law in laws:
            U = [out[(law, r)][0] for r in RHOS]; MAC = np.zeros((n, n))
            for i in range(n):
                for j in range(n): MAC[i, j] = np.mean(np.linalg.svd(U[i].T@U[j], compute_uv=False)**2)
            D = 1-MAC; best = None
            for med in itertools.combinations(range(n), 3):
                lab = np.argmin(D[:, med], axis=1); c = sum(D[i, med[lab[i]]] for i in range(n))
                if best is None or c < best[0]: best = (c, med, lab)
            js[str(law)] = dict(MAC=MAC.tolist(), labels=best[2].tolist(), dev=[float(out[(law, r)][1]) for r in RHOS])
            print('law', law, 'labels', best[2].tolist(), 'dev', ' '.join('%.2g' % out[(law, r)][1] for r in RHOS))
        json.dump(js['2.0'], open(OUTD+'e6_results.json', 'w'))
        D1 = json.load(open('o2_dahl.json'))['-1.0']
        print('Dahl i=1 MAC max |diff| vs o2_dahl.json:', float(np.abs(np.array(js['-1.0']['MAC'])-np.array(D1['MAC'])).max()),
              ' labels equal:', js['-1.0']['labels'] == D1['labels'])
    elif mode == 'fim':
        import og_exp as ex
        from og_core import THETA_NOM
        S5 = [0, 4, 8, 10, 6]; F1 = np.load('e1_F.npy')
        for rho, ref in ((2.0, F1[0, 7][S5].sum(0)), (0.5, F1[0, 3][S5].sum(0)), (5.0, None)):
            F = ex.channel_info(THETA_NOM, ex.amplitude(rho))[0][S5].sum(0)
            if ref is not None: print('rho=%g max rel diff vs e1_F: %.3e' % (rho, np.abs(F-ref).max()/np.abs(ref).max()), flush=True)
            else: np.save(OUTD+'fim_rho5.npy', F); print('rho=5 saved; diag', np.diag(F), flush=True)
    print('%s written to %s, elapsed %.1fs' % (mode, OUTD, time.time()-t0))
