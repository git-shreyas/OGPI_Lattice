# OGPI_Lattice

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25090695.svg)](https://doi.org/10.5281/zenodo.25090695)

Code and results for two papers on the slip laws of bolted joints in steel lattice structures: one on their identifiability, one on learning them from vibration records with a neural network inside the structural solver.

The code models steel lattice structures whose braces are connected by bolted joints with hysteretic slip. Each brace is an elastic bar in series with a joint, and the joint follows a single-state rate law (Bouc–Wen, Dahl or a learned neural closure). These bar–joint elements are assembled into the equations of motion and integrated with an implicit Newmark scheme. On this operator the code computes Fisher information and Cramér–Rao bounds to show how the identifiability of the joint slip load depends on the activation ratio. It fits a 25-weight neural closure of the joint rate law by output error inside the exact operator (Levenberg–Marquardt). For comparison it trains a soft-penalty physics-informed neural network (PINN) baseline in JAX. Three structures are modelled: a 12-DOF planar lattice, a 40-DOF planar transmission tower and a 108-DOF three-dimensional tower.

All data are simulated. The study is computational and uses no experimental measurements.

## Papers

The code and results support two papers:

> Shreyas A V, M B Ananthayya, P K Umesha. *Activation-governed identifiability of bolted-joint slip laws in steel lattice structures: a scaling law, a linearity test and transmission-tower applications.* Submitted for publication, 2026.

> Shreyas A V, M B Ananthayya, P K Umesha. *Identifying the slip law of bolted joints in steel lattice structures from vibration records with a neural network inside the structural solver.* Submitted for publication, 2026.

Versions 1.0.0 to 1.0.2 were archived while this work was a single manuscript and carry its earlier titles.

The papers have not been published yet; these citations will be updated with the journal references once they exist.

This repository is archived on Zenodo. Version 1.0.2, the version cited in the paper, has the DOI [10.5281/zenodo.25469609](https://doi.org/10.5281/zenodo.25469609); it adds the PINN runs with matched sign smoothing and restarts (`python_twin/run_pinn7.py`) to version 1.0.1 ([10.5281/zenodo.25112137](https://doi.org/10.5281/zenodo.25112137)), which added the scripts for the Supplementary figures to version 1.0.0 ([10.5281/zenodo.25090696](https://doi.org/10.5281/zenodo.25090696)). The DOI [10.5281/zenodo.25090695](https://doi.org/10.5281/zenodo.25090695) always points to the latest version. `CITATION.cff` gives the citation for this repository.

## Two implementations

The model is implemented twice:

* a **MATLAB package**: the top-level `ogpi_*.m` files, plus `tower3d/` and `matlab_check/`;
* a **Python twin** in `python_twin/`, written with NumPy and Numba. It also contains the neural closure, the soft-penalty PINN baselines (JAX), the planar-tower studies and the later analyses.

The MATLAB and Python implementations agree on every check that was run in both (in most cases to the printed digits); the checks are listed under [Verification status](#verification-status).

## Repository layout

| Path | Contents |
|---|---|
| `ogpi_*.m` | MATLAB package: model, joint laws, Newmark integrator, Fisher information, Levenberg–Marquardt fitting, studies E1–E6, O2 identifiability study and self-test. The files must stay at the top level because they call each other by name. |
| `tower3d/` | MATLAB 3D tower (`ogpi3_*.m`) and the transcribed MATLAB output of its studies (`studies_output_MATLAB.txt`) |
| `matlab_check/` | MATLAB cross-check of the theory results (`ogpi_check_theory.m`), the per-joint versions of `ogpi_joint_local.m` and `ogpi_joint_step.m` used by it and by `tower3d/`, and the transcribed output |
| `results/` | Summary PNGs written by the MATLAB package and the Python twin |
| `python_twin/` | Python twin, neural closure, PINN, tower and further analysis scripts, and their results. Run every script from this folder. |
| `python_twin/paper_figures/` | One script per paper figure (`figNN_<name>.py`) and `make_all.py`, which draws all of them from the stored results |
| `python_twin/supp_figures/` | One script per figure of the Supplementary Material (`figSNN_<name>.py`, and a TikZ file for Figure S6), `make_all.py`, and in `data/` four recomputed inputs with `make_data.py`, which computes them |
| `python_twin/results_softpinn/` | PINN runs (JSON, logs, trained networks as `.pkl`) |
| `python_twin/results_review/` | Closure laws and parametric baselines, profile likelihood, Laplace calibration, time-step and rate-scale checks, marginal bounds, and the generated LaTeX tables `tab_*.tex` |
| `python_twin/results_regime/` | Linearity (regime-detection) test |
| `python_twin/results_theory/` | Fisher-theory checks, including the exact-sign runs |
| `python_twin/results_tower/` | Planar-tower studies |
| `python_twin/results_explain/` | Tower mechanism and cost-landscape analyses |
| `python_twin/results_3d/` | Python 3D-tower studies |
| `python_twin/theory_eps/` | Copies of five modules with the sign smoothing set to `1e-6` (exact-sign theory runs) |
| `tw_eps*/results_review/` | Results of the smoothing-width and rate-scale study (see below) |
| `figures/` | Output folder of the original figure scripts in `python_twin/` (empty in the repository) |
| `docs/` | `MATLAB_package.md`: the MATLAB studies E1–E6 and their verification status |
| `make_eps_copies.sh` | Recreates the `tw_eps*` working copies of `python_twin/` |
| `python_twin/requirements.txt` | Pinned Python environment (the root `requirements.txt` points to it) |

## Requirements

* **MATLAB package:** MATLAB R2026b (used for the stored MATLAB results) or GNU Octave 10. The Parallel Computing Toolbox is optional; `ogpi_run_all('full')` needs it to finish in reasonable time.
* **Python twin:** Python 3.13 with NumPy 2.5, SciPy 1.18, Numba 0.68, Matplotlib 3.11 and JAX 0.12. The exact versions are pinned in `python_twin/requirements.txt`.

## Quick start

### MATLAB

From the repository root:

```matlab
ogpi_selftest            % self-test (7 checks)
ogpi_run_all('quick')    % self-test and a reduced run of the studies
```

Further entry points:

```matlab
ogpi_run_E1; ogpi_run_E4; ogpi_run_E3; ogpi_run_E5(30); ogpi_run_E6   % individual studies
ogpi_run_all('full')     % all studies at full size (Parallel Computing Toolbox recommended)
ogpi_O2_identifiability  % O2 identifiability study (nbw < 0 selects the Dahl law)
ogpi_make_figures
```

In MATLAB Online, run the studies one at a time. The theory cross-check and the 3D tower use the per-joint functions in `matlab_check/`, which must take precedence over the root versions of `ogpi_joint_local.m` and `ogpi_joint_step.m`:

```matlab
root = pwd;
addpath(root); addpath(fullfile(root, 'matlab_check'));   % matlab_check ahead of the root on the path
cd(fullfile(root, 'matlab_check')); ogpi_check_theory
cd(fullfile(root, 'tower3d'));      R = ogpi3_studies;
```

`docs/MATLAB_package.md` lists the studies.

### Python

```sh
cd python_twin
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python run_e1.py                   # example study; writes e1_F.npy
.venv/bin/python paper_figures/make_all.py   # redraws the paper figures from the stored results
.venv/bin/python supp_figures/make_all.py    # redraws the Supplementary figures
```

* Run every script from `python_twin/`. The scripts read and write paths relative to that folder, and several of them read `e1_F.npy`.
* Set the thread variables to 1 before running any multiprocessing script.
* The shell launchers (`run_*.sh`, `results_review/queue_*.sh`, `results_softpinn/queue_cont.sh`) expect the virtual environment at `python_twin/.venv`. They are the queues used for the stored runs and record how each run was launched; some of them wait for earlier jobs.
* The PINN runs reported in the paper used an earlier JAX version. A re-run of the causal-training configuration with JAX 0.12 is stored as `results_softpinn/pinn3_repro_causal100_s0.json`; it reproduces the reported values to all printed digits.
* `python_twin/README.md` describes the modules and the individual runs.

## Reproducing the paper

The stored result files hold the outputs used in the paper. The "Data" column names the script that computes the results and the files it writes. The figure scripts in `python_twin/paper_figures/` read only stored results, except for Figures 3 and 5, which re-run short simulations. Paths are relative to `python_twin/`. A few run scripts write to the working folder; the stored copies are in the result folders named here.

### Figures

| Figure | File | Data | Drawn by |
|---|---|---|---|
| 1 | `fig1_model` | Lattice geometry from `og_core.py` (no stored results) | `paper_figures/fig01_fig1_model.py` |
| 2 | `fig_tower_model` | `run_tower_ident.py` → `results_tower/tower_ident.json`; `run_tower_sensors.py` → `results_tower/tower_sensors.json` | `paper_figures/fig02_fig_tower_model.py` |
| 3 | `fig_tower3d_model` | 3D model from `og3d.py`; `run3d_studies.py` → `results_3d/studies_python.json`; short simulations in the figure script | `paper_figures/fig03_fig_tower3d_model.py` |
| 4 | `fig_schematic` | None (method schematic) | `paper_figures/fig04_fig_schematic.py` |
| 5 | `fig_loops` | Short simulations in the figure script; `run_o4.py` → `results_o4_main.json`; `run_pinn2.py` → `results_softpinn/pinn2_causal100_s0.json` | `paper_figures/fig05_fig_loops.py` |
| 6 | `fig2_identifiability` | `run_e1.py` → `e1_F.npy`; `run_o2_dahl.py` → `o2_dahl.json` | `paper_figures/fig06_fig2_identifiability.py` |
| 7 | `fig3_maps_conditioning` | `run_o2_map.py` → `o2_map.json`; `run_cond.py` → `cond_results.json` | `paper_figures/fig07_fig3_maps_conditioning.py` |
| 8 | `fig_lintest` | `run_lintest.py` (noise level set by the environment variable `NOISE`) → `results_regime/lintest_{lattice,tower}*.json` (1, 3 and 10% noise); Fisher brackets from `mac2_common.py` | `paper_figures/fig08_fig_lintest.py` |
| 9 | `fig_theory` | `theory_B.py` and `theory_eps/theory_B.py` → `results_theory/theoryB_*.json`; `theory_C.py` → `results_theory/theoryC_tower.json`; `run_lintest.py`; `run_tower_het.py` → `results_tower/tower_het.json` | `paper_figures/fig09_fig_theory.py` |
| 10 | `fig6_closure` | `run_o4.py` → `results_o4_main.json`; restarts: `run_o4_restart.py` → `results_review/o4_lattice_restart.json` | `paper_figures/fig10_fig6_closure.py` |
| 11 | `fig_laplace_B` | `run_laplace_closure.py` → `results_review/laplace_closure.json` | `paper_figures/fig11_fig_laplace_B.py` |
| 12 | `fig7_softpinn` | `run_pinn.py`, `run_pinn2.py`, `run_pinn3.py`, `run_pinn4.py` → `results_softpinn/pinn*.json`; `reeval_truelaw.py` → `results_review/reeval_truelaw.json`; closure from `results_o4_main.json` | `paper_figures/fig12_fig7_softpinn.py` |
| 13 | `fig_tower_ident` | `run_tower_ident.py`, `run_tower_sensors.py` → `results_tower/`; lattice reference from `e1_F.npy` and `o2_dahl.json` | `paper_figures/fig13_fig_tower_ident.py` |
| 14 | `fig_tower_results_v1` | `run_tower_sensors.py`, `run_tower_o4.py`, `run_tower_restart.py`, `run_tower_het.py` → `results_tower/` | `paper_figures/fig14_fig_tower_results_v1.py` |
| 15 | `fig_tower3d_results` | `run3d_studies.py` → `results_3d/studies_python.json` (MATLAB: `tower3d/ogpi3_studies.m`) | `paper_figures/fig15_fig_tower3d_results.py` |
| 16 | `fig_synthesis` | `run_explain.py`, `run_landscape.py` → `results_explain/`; tower results in `results_tower/`, `results_regime/lintest_tower.json`, `results_theory/theoryB_tower.json`, `results_theory/theoryC_tower.json` | `paper_figures/fig16_fig_synthesis.py` |

### Tables

| Table | Label | Data | Tabulated by |
|---|---|---|---|
| 1 | `tab:stick` | Null space and misalignment: `run_o2_dahl.py` and `ogpi_O2_identifiability.m` (lattice); fitted exponents: `results_review/exponents_window.json`; Δt/2 column: `run_dt_half.py` → `sum_dt_half.py` → `results_review/dthalf_summary.json`; exact sign: runs with `EPS_S = 1e-6` (`theory_eps/`, `tw_eps1e-6/`). For the tower rows see `python_twin/README.md`. | — |
| 2 | `tab:design` | `design_rule.py` → `results_review/design_rule.json` (reads `o2_map.json` and `results_tower/tower_T.json` from `run_o2_map.py` and `run_tower_T.py`) | — |
| 3 | `tab:boundaries` | `run_lintest.py` → `results_regime/lintest_{lattice,tower}.json`; Fisher brackets from `mac2_common.py`; boundaries at 1.5 and c\* in `results_review/dthalf_summary.json` (`sum_dt_half.py`) | — |
| 4 | `tab:theory` | `theory_B.py` → `results_theory/theoryB_{lattice,tower}.json` (ε = 10⁻³); `theory_eps/theory_B.py` → `results_theory/theoryB_*_eps1e-6.json` (ε = 10⁻⁶); MATLAB cross-check `matlab_check/ogpi_check_theory.m` | — |
| 5 | `tab:closure` | `run_o4.py` → `results_o4_main.json`; `run_o4_restart.py` → `results_review/o4_lattice_restart.json` | — |
| 6 | `tab:closure3` | `run_closure_more.py laws` → `results_review/closure_laws.json` | — |
| 7 | `tab:baseline` | `run_closure_baseline.py` → `results_review/closure_baseline_*.json`; `run_closure_more.py laws2_*` → `results_review/closure_laws2_*.json`; `sum_closure_baseline.py` → `results_review/closure_baseline_summary.json` | `make_tab_baseline.py` → `results_review/tab_baseline_main.tex` |
| 8 | `tab:closure2` | `run_o4_review.py`, `run_o4_perturblin.py`, `run_o4_staged.py` (launchers `run_o4_*.sh`) → `results_review/o4_*.json` | `make_tab_closure2.py` (full table in the Supplement) |
| 9 | `tab:calibration` | `run_laplace_cal.py` → `results_review/laplace_cal.json` | — |
| 10 | `tab:pinn` | `run_pinn.py`, `run_pinn2.py`, `run_pinn3.py`, `run_pinn4.py` → `results_softpinn/pinn*.json`; closure row from `results_o4_main.json` | — |
| 11 | `tab:pinn-true` | True-law runs of `run_pinn.py`, `run_pinn2.py`, `run_pinn3.py`, `run_pinn4.py` → `results_softpinn/`; scored with the true law by `reeval_truelaw.py` → `results_review/reeval_truelaw.json` | — |
| 12 | `tab:pinndiag` | `pinn_diag_truth.py` → `results_softpinn/diag_truth.json`; `pinn_diag_net.py` → `results_review/pinn_diag_net.json` | — |
| A.1 | `tab:verif` | MATLAB: `ogpi_selftest.m`, `ogpi_O2_identifiability.m`, `ogpi_run_E3.m`, `ogpi_run_E4.m`, `matlab_check/ogpi_check_theory.m`, `tower3d/ogpi3_studies.m`; Python counterparts in `python_twin/` | — |

"—" means the values were typeset in the paper from the result files; no script writes that table.

Supplementary tables written by scripts (all in `python_twin/results_review/`):

| Output | Pipeline |
|---|---|
| `tab_baseline_main.tex`, `tab_baseline_supp.tex` | `run_closure_baseline.py` → `sum_closure_baseline.py` → `make_tab_baseline.py` |
| `tab_dthalf_supp.tex` | `run_dt_half.py` → `sum_dt_half.py` → `make_tab_dthalf.py` |
| `tab_rate_supp.tex`, `tab_marginal_supp.tex` | `sum_rate.py`, `sum_marginal.py`, `compare_mismatch.py` → `make_facts_rate.py` → `make_tab_rate.py` |

### Smoothing-width and rate-scale study (`tw_eps*`)

The joint law smooths the sign function with width `EPS_S`, set in `og_core.py`, `og_het.py` and `og_nn.py` (default `1e-3`). The time-step and rate-scale checks and the exact-sign marginal bounds were run from copies of `python_twin/` placed next to it, each differing only in `EPS_S`: `tw_eps5e-4`, `tw_eps2.5e-4`, `tw_eps1e-4`, `tw_eps5e-5` and `tw_eps1e-6`. Only their result folders are stored. The summary scripts in `python_twin/` (`sum_rate.py`, `sum_marginal.py`, `compare_mismatch.py`) read them as `../tw_eps*/results_review/`. To recreate the copies before re-running the study:

```sh
sh make_eps_copies.sh   # copies python_twin/*.py and e1_F.npy into each tw_eps* folder and sets EPS_S
```

Pipeline, run from `python_twin/` (and from the copies where stated):

* `run_dt_half.py` (environment variables `PART`, `STRUCT`, `DTFAC`, `NPROC`; also run in the `tw_eps*` copies) → `sum_dt_half.py` → `make_tab_dthalf.py`
* `run_marginal.py` → `sum_marginal.py`
* `mismatch.py` (run here and in `../tw_eps5e-4`) → `compare_mismatch.py`
* `sum_rate.py` → `make_facts_rate.py` → `make_tab_rate.py`

The launch order used is recorded in `results_review/queue_dthalf.sh` and `results_review/queue_rate*.sh`.

### Original figure scripts

The paper figures were first drawn by the scripts below, which write to `../figures/`. Some of them also draw supplementary figures and the graphical abstract.

| Figures | Script |
|---|---|
| fig1_model, fig2_identifiability, fig3_maps_conditioning, fig4_mac, fig5_supporting | `paper_figs.py` |
| fig_loops, fig_mc_crlb, fig_timehist, fig_schematic | `paper_figs2.py`, `fig_schematic.py` |
| fig_theory | `fig_theory.py` |
| fig_lintest | `fig_lintest.py` |
| fig_laplace_B, fig_profile_A, fig_orbit_B | `novelty_figs.py` |
| fig7_softpinn | `plot_pinn_paper.py` |
| fig_closure_arch | `fig_closure_arch.py` |
| fig_tower_model | `fig_tower_model.py` |
| fig_tower_ident | `tower_figs.py` |
| fig_tower_results_v1 | `tower_res_v1.py` |
| fig_tower_response, fig_tower_info | `tower_figs4.py`, `tower_figs5.py` |
| fig_tower3d_model, fig_tower3d_results | `fig3d.py` |
| fig_synthesis, fig_mechanism, fig_landscape | `fig_explain.py` |
| graphical abstract | `ga_paper.py` |
| `results/ogpi_O4_closure.png`, `results/ogpi_O4_softpinn.png` | `sum_o4.py`, `plot_pinn.py` |

Some inputs of these older scripts were not kept under the names they open:

* `e3_results.json`, `e5_results.json` (written by `run_e3.py`, `run_e5.py`) and `e6_results.json`, read by `paper_figs.py` for fig4_mac and fig5_supporting, and `fim_rho5.npy`, read by `paper_figs2.py` for fig_mc_crlb. They were recomputed with the repository code and are stored in `python_twin/supp_figures/data/`; `supp_figures/make_data.py` recomputes each of them byte for byte (see `supp_figures/README.md`);
* `o4_main.json`, read by `paper_figs2.py`, `sum_o4.py` and `plot_pinn.py`. `run_o4.py` writes `o4_<tag>.json`; the stored run is `results_o4_main.json`.

The figures of the Supplementary Material are drawn by `python_twin/supp_figures/`, which reads these files from where they are stored.

`results_review/exponents_window.json` (Table 1) has no generating script in the repository.

## Verification status

The following were run in MATLAB R2026b (MATLAB Online) and agree with the Python twin:

* the self-test (7 of 7 checks, also with the Dahl joint law);
* E1 (quick and full grid) and O2 (Bouc–Wen n = 2; Dahl i = 1, 2): scaling slope, null-space alignment, MAC clustering and record-length map at T = 1 and 8 s;
* E3 on a reduced grid: 5 of the 10 cases (ρ = 0.75 with springs of 10² and 10³ N/m; ρ = 2 with 10², 10³ and 10⁴ N/m);
* E4: all 15 cases (ρ = 0.5, 0.75, 1, 2, 4; k = 3, 4, 5), with greedy and exhaustive sensor placement equal;
* E6 and the E1 figures of `ogpi_make_figures`;
* the theory cross-check on the lattice (`matlab_check/`): λ identical to six digits, largest relative difference 7 × 10⁻⁵;
* the 3D-tower studies (`tower3d/`): modes, excitation direction, identifiability and per-face slip loads, equal to the printed digits.

Run in Python only: E2 (Monte Carlo identification), E5 (staged against simultaneous fitting), the planar-tower studies, the neural closure, the PINN baselines and the later analyses in `results_review/`.

The MATLAB result files are not stored here. The MATLAB runs are documented by the transcribed console output in `tower3d/studies_output_MATLAB.txt` and `matlab_check/check_theory_output_MATLAB.txt` and by the summary PNGs in `results/`. Appendix A of the paper (Table A.1) lists the checks.

## Licence

MIT; see `LICENSE`.

## Citation

See `CITATION.cff`.
