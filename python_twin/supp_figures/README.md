# Supplementary figures

One script per figure of the Supplementary Material, numbered as in the Supplement. Each script draws the figure at the size used there (472 pt wide, or 283 pt for Figure S8) and writes it to `out/<name>.pdf`. Figure S6 is a TikZ drawing built with pdflatex. The scripts follow the conventions of `../paper_figures/`.

Run from `python_twin/`:

```sh
cd python_twin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python supp_figures/make_all.py                   # all 12 figures
.venv/bin/python supp_figures/figS10_fig_tower_info.py      # a single figure
```

Each script changes to `python_twin/` itself, so it also works when it is started from another folder. All input paths are relative to `python_twin/`.

| Figure | Script | Output | Inputs (relative to `python_twin/`) |
|---|---|---|---|
| S1 | `figS01_fig5_supporting.py` | `fig5_supporting.pdf` | `e2_results.json`, `supp_figures/data/e3_results.json`, `supp_figures/data/e5_results.json` |
| S2 | `figS02_fig4_mac.py` | `fig4_mac.pdf` | `supp_figures/data/e6_results.json`, `o2_dahl.json` |
| S3 | `figS03_fig_mc_crlb.py` | `fig_mc_crlb.pdf` | `e2_results.json`, `e1_F.npy`, `supp_figures/data/fim_rho5.npy` |
| S4 | `figS04_fig_profile_A.py` | `fig_profile_A.pdf` | `results_review/profile_lnFy_v3.json` |
| S5 | `figS05_fig_closure_arch.py` | `fig_closure_arch.pdf` | `results_o4_main.json` |
| S6 | `figS06_fig_pinn_eqs.tex` | `fig_pinn_eqs.pdf` | none (pdflatex; build command in the file header) |
| S7 | `figS07_fig_timehist.py` | `fig_timehist.pdf` | `results_o4_main.json`, `results_softpinn/pinn2_causal100_s0.json`; lattice model from `og_exp_nn` |
| S8 | `figS08_fig_orbit_B.py` | `fig_orbit_B.pdf` | `results_review/b1_orbit.json` |
| S9 | `figS09_fig_tower_response.py` | `fig_tower_response.pdf` | `results_regime/lintest_tower.json`; tower model from `og_exp_tower` |
| S10 | `figS10_fig_tower_info.py` | `fig_tower_info.pdf` | `results_tower/tower_F.npy`, `results_tower/tower_T.json`, `results_tower/tower_o4_main.json`, `results_tower/tower_o4_restart.json`, `results_regime/lintest_tower.json`; tower model from `og_exp_tower` |
| S11 | `figS11_fig_mechanism.py` | `fig_mechanism.pdf` | `results_explain/sens_tower.npz`, `results_explain/linres_tower.json` |
| S12 | `figS12_fig_landscape.py` | `fig_landscape.pdf` | `results_explain/landscape_tower.json` |

Figures S7, S9 and S10 integrate the equations of motion: S7 for the truth and the four fitted lattice models, S9 for the tower at four activation levels and once with stiff joints, S10 for the held-out tower record. Each takes a few seconds. The other scripts only read stored results.

## Input files in `data/`

Four inputs of the original figure scripts were not kept in `python_twin/`. They were recomputed with the repository's own code by `make_data.py`, whose docstring states exactly how each file is obtained:

* `e3_results.json` and `e5_results.json` (Figure S1): the task functions of `run_e3.py` and `run_e5.py`, unmodified;
* `e6_results.json` (Figure S2): `run_o2_dahl.work` for Bouc–Wen n = 2 with the exhaustive k = 3 medoid clustering of `run_o2_dahl.py`, the computation of `ogpi_run_E6.m`. The same call for Dahl i = 1 reproduces `o2_dahl.json` exactly;
* `fim_rho5.npy` (Figure S3): the CRLB code path of `run_e2.py` at rho = 5. The same call at rho = 0.5 and 2 reproduces `e1_F.npy` exactly.

```sh
.venv/bin/python supp_figures/make_data.py e6           # recompute into supp_figures/out/data/ for comparison
.venv/bin/python supp_figures/make_data.py e6 --save    # overwrite supp_figures/data/e6_results.json
```

Each mode reproduces its stored file byte for byte (`e3` and `e5` take several minutes).

The Dahl i = 1 curve of Figure S2 (c) is a list of ten values written in the plot code, as in `paper_figs.py`, because `o2_dahl.json` stores no deviatoric share. `make_data.py e6` recomputes and prints these values, and they agree with the list to the two significant figures given.

## Relation to the original figure scripts

The plotting code is taken from the original scripts named in each docstring (`paper_figs.py`, `paper_figs2.py`, `novelty_figs.py`, `fig_closure_arch.py`, `tower_figs4.py`, `tower_figs5.py`, `fig_explain.py`). Only the figure size, font sizes, line widths, panel arrangement and the placement of legends and annotations differ. The data, curves, markers, colours, labels and printed numbers are the same.

## Check against the Supplement

With Python 3.13.1 and the packages pinned in `python_twin/requirements.txt`, each PDF written by the Python scripts is byte-for-byte identical to the corresponding figure of the Supplementary Material, apart from the `CreationDate` entry. For Figure S6 the pdflatex output agrees apart from `CreationDate`, `ModDate` and the document `ID`. All pages rendered at 150 dpi agree pixel for pixel.
