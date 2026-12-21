# Python twin (numba) of the MATLAB package

Same model, used for fast exploration and cross-checks. Requires numpy, scipy, numba and matplotlib, and JAX for the PINN scripts; the versions are pinned in `requirements.txt`. Set `OMP_NUM_THREADS=1` (and the BLAS equivalents) before running the multiprocessing scripts.

* `og_core.py` joint laws Bouc-Wen (`nbw > 0`) and Dahl (`nbw < 0`), assembled operators, Newmark.
* `og_nn.py` the same with the law passed as an array `P`: `P[0] > 200` Bouc-Wen with exponent `P[0]-200` and general (beta, gamma) = (`P[1]`, `P[2]`), `> 100` pinched Bouc-Wen, `> 0` Bouc-Wen, `< 0` Dahl, `== 0` neural closure (26 numbers: P[0] = 0, then 6x2 weights, 6 biases, 6 output weights, 1 output bias).
* `og_exp.py`, `og_exp_nn.py` experiment helpers (Jacobians, Fisher information, Levenberg-Marquardt).
* `run_e1/e2/e3/e5.py` studies E1, E2, E3, E5; `run_o2_dahl.py`, `run_o2_map.py` O2 completion; `run_cond.py` Fisher-conditioning test; `run_o4.py`, `sum_o4.py` neural closure experiment (O4).
* `results_o4_main.json`, `cond_results.json`, `o2_dahl.json`, `o2_map.json` saved outputs.
Scripts expect to be run from this folder; some read `e1_F.npy` (produced by `run_e1.py`).

## Adaptive-loss PINN check
* `pinn_adaptive.py`: soft-penalty PINN with adaptive loss balancing, either learning-rate annealing (`lra`, Wang, Teng & Perdikaris 2021) or gradient-norm balancing (`gradnorm`, Wang et al. 2023). Weights are recomputed every 1000 Adam steps from gradients with respect to the network weights, smoothed with alpha = 0.9, and frozen for L-BFGS. Everything else (data, unknowns, network, schedule, evaluation) is as in `pinn_causal.py`.
* `run_pinn3.py RHO SEEDS ITERS LBFGS CONF TAG`, with CONF one of `lra`, `gradnorm`, `lra_truelaw` and `causal100` (a re-run of the published causal configuration with current library versions). Writes `results_softpinn/pinn3_<tag>.json`.
* `run_pinn3_streams.sh` launches the six runs used in the paper (nohup + caffeinate).
* Environment: `.venv/` in this folder (Python 3.13, numpy 2.5, scipy 1.18, numba 0.68, JAX 0.12). Recreate it with `python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt`. The PINN runs reported in the paper used an earlier JAX version; `results_softpinn/pinn3_repro_causal100_s0.json` is the re-run of the causal configuration with JAX 0.12.

## Closure calibration, profile likelihood and PINN diagnostics
All run from this folder with `.venv/bin/python`; outputs in `results_review/` unless stated.
* `est_sigma_thresholds.py`: linearity-test boundaries and smallest detectable slip-load scatter with sigma estimated from a 1-s noise-only segment (F-distribution threshold 1.17 lattice, 1.16 tower). Stored results only. -> `est_sigma_thresholds.json`.
* `abs_noise_maps.py`: Fisher maps and design-rule entries rescaled to absolute noise (nu x response at rho = 1); one clean simulation per grid point. -> `abs_noise_maps.json`.
* `run_profile_cov.py`: coverage of the 95% profile interval of ln F_y at the boundary cases, 30 realisations per case, data at the identification step ('same') or half of it ('half'); Gauss-Newton polish and Newton decrement at the optimum. -> `profile_cov.json`.
* `run_laplace_cal.py NREAL`: closure fits at rho = 2, 5 over NREAL noise realisations, same / half step; Laplace sd of ln F_y and band coverage across realisations; gradient norm and Newton decrement at LM termination. -> `laplace_cal.json`.
* `run_closure_more.py STUDY [RHOS] [SEEDS]`: further closure runs, layout S5, same data, starts and restart rule as `run_o4.py`. `laws`: truths Bouc-Wen n = 1, 4, Bouc-Wen n = 2 with beta = 0.75, gamma = 0.25, Dahl i = 2 (oracle, misspecified, closure with Laplace band); `start1`: slip-load start offset by exactly +-1 in ln F_y; `ridge`: closure and band with ridge 1e-3 and 1e-1. ln F_y is bounded to +-10 of nominal in every LM step; `RESUME=1` keeps finished records. -> `results_review/closure_{laws,start1,ridge}.json`.
* `pinn_truestates.py`: true lattice trajectory (u, delta_j, z) at dt_true.
* `pinn_orbit_dist.py`: distance of saved PINN networks to the scale orbit. -> `pinn_orbit_dist.json`.
* `pinn_warm.py MODE` (MODE = adam or lbfgs): true-law z-unit PINN warm-started at the truth (network pre-fitted to the true states, ln F_y at the truth). -> `results_softpinn/pinn_warm_MODE.json`, `_net.pkl`. `pinn_causal.train_causal` has two optional arguments, `net0` and `lnFy0`, for this.
* `run_pinn7.py RHO SEED TRY CONF` (CONF = `causal100` or `causal100_fyscaled`): the causal, L-BFGS-refined PINN with the closure's sign smoothing (1.6 delta_y per second, set through `pinn_soft.SIGN`; all earlier runs use 0.05) and the closure's restart rule (TRY = 0 is the first fit, 1 and 2 are restarts from a new slip-load start, new closure weights and a new network, through the `restart` argument of `pinn_causal.train_causal`). -> `results_softpinn/pinn7_<conf>_s<seed>_try<k>.json` and `.log`. `run_pinn7_all.sh` is the queue used for the 18 stored fits (rho = 2, seeds 0-2); `summarise_pinn7.py` applies the restart rule (first fit kept if its cost is below 1.5 times the floor, otherwise the fit of lowest cost) and writes `results_softpinn/pinn7_summary.json`. The defaults of `pinn_soft.py` and `pinn_causal.py` are unchanged, so the earlier runs reproduce.
* `e2_results.json` was regenerated with `run_e2.py 30`.
