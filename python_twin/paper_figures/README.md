# Paper figures

One script per figure of the paper. Each script draws the figure at the size used in the paper and writes it to `out/<name>.pdf`. The scripts read stored result files from this repository. Figures 3 and 5 also read cached arrays in `data/`, which they can recompute on request. By default no script integrates the equations of motion.

Run from `python_twin/`:

```sh
cd python_twin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python paper_figures/make_all.py              # all 16 figures
.venv/bin/python paper_figures/fig09_fig_theory.py      # a single figure
```

Each script changes to `python_twin/` itself, so it also works when it is started from another folder. All input paths are relative to `python_twin/`.

| Figure | Script | Output | Inputs (relative to `python_twin/`) |
|---|---|---|---|
| 1 | `fig01_fig1_model.py` | `fig1_model.pdf` | none (lattice geometry from `og_core.build_model`) |
| 2 | `fig02_fig_tower_model.py` | `fig_tower_model.pdf` | `results_tower/tower_ident.json`, `results_tower/tower_sensors.json`; tower model from `og_exp_tower` |
| 3 | `fig03_fig_tower3d_model.py` | `fig_tower3d_model.pdf` | `paper_figures/data/cache_tower3d.npz`, `paper_figures/data/theta3.npy` (with `--simulate`: `og3d` and `results_3d/studies_python.json`) |
| 4 | `fig04_fig_schematic.py` | `fig_schematic.pdf` | none |
| 5 | `fig05_fig_loops.py` | `fig_loops.pdf` | `paper_figures/data/cache_loops.npz` (with `--simulate`: `og_nn`, `og_exp_nn`, `results_o4_main.json`, `results_softpinn/pinn2_causal100_s0.json`) |
| 6 | `fig06_fig2_identifiability.py` | `fig2_identifiability.pdf` | `e1_F.npy`, `o2_dahl.json` |
| 7 | `fig07_fig3_maps_conditioning.py` | `fig3_maps_conditioning.pdf` | `o2_map.json`, `cond_results.json` |
| 8 | `fig08_fig_lintest.py` | `fig_lintest.pdf` | `results_regime/lintest_{lattice,tower}.json`, `results_regime/lintest_{lattice,tower}_n0.01.json`, `results_regime/lintest_{lattice,tower}_n0.10.json`; through `mac2_common`: `e1_F.npy`, `o2_dahl.json`, `results_tower/tower_ident.json` |
| 9 | `fig09_fig_theory.py` | `fig_theory.pdf` | `results_theory/theoryB_{lattice,tower}.json`, `results_theory/theoryB_{lattice,tower}_eps1e-6.json`, `results_theory/theoryC_tower.json`, `results_regime/lintest_{lattice,tower}.json`, `results_tower/tower_het.json`; `og_tower.LEVELS` |
| 10 | `fig10_fig6_closure.py` | `fig6_closure.pdf` | `results_o4_main.json` |
| 11 | `fig11_fig_laplace_B.py` | `fig_laplace_B.pdf` | `results_review/laplace_closure.json` |
| 12 | `fig12_fig7_softpinn.py` | `fig7_softpinn.pdf` | `results_softpinn/pinn*.json` (the files named in the script), `results_review/reeval_truelaw.json`, `results_o4_main.json` |
| 13 | `fig13_fig_tower_ident.py` | `fig_tower_ident.pdf` | `results_tower/tower_ident.json`, `e1_F.npy`, `o2_dahl.json`; tower model from `og_exp_tower` |
| 14 | `fig14_fig_tower_results_v1.py` | `fig_tower_results_v1.pdf` | `results_tower/tower_sensors.json`, `results_tower/tower_het.json`, `results_tower/tower_o4_main.json`, `results_tower/tower_o4_restart.json`; `og_nn.hlaw` |
| 15 | `fig15_fig_tower3d_results.py` | `fig_tower3d_results.pdf` | `results_3d/studies_python.json` |
| 16 | `fig16_fig_synthesis.py` | `fig_synthesis.pdf` | `results_explain/sens_tower.npz`, `results_tower/tower_ident.json`, `results_tower/tower_o4_main.json`, `results_tower/tower_o4_restart.json`, `results_theory/theoryB_tower.json`, `results_theory/theoryC_tower.json`, `results_regime/lintest_tower.json`; tower model from `og_exp_tower` |

Figures 2, 13 and 16 build the tower model and, for Figures 2 and 16, solve the eigenvalue problem of the initial tangent stiffness. Figure 14 evaluates the stored closure weights with `og_nn.hlaw`. None of these steps integrates the equations of motion.

## Cached arrays (`data/`)

Figures 3 and 5 plot quantities from short deterministic simulations.

* `cache_loops.npz` (Figure 5) holds the ten curves of the figure in plotting order (`x0`, `y0`, ..., `x9`, `y9`) and their line styles (`meta`). The curves are joint force-slip loops of the 12-DOF lattice at rho = 0.5, 2 and 5 (4 s, dt = 0.000625 s), and the replay of four joint laws along the elongation history of the most loaded brace at rho = 2.
* `cache_tower3d.npz` (Figure 3) holds the 3D tower geometry (`M_X`, `M_conn`, `M_isj`, `M_face`, `M_dofmap`), the eigenvalues and mode shapes of the initial tangent at the nominal parameters (`w2`, `Phi`), and the peak brace forces of two 6 s runs at rho = 2 with excitation at 0 and 45 degrees (`Npk0`, `Npk45`). `theta3.npy` is `og3d.THETA_NOM`.

`--simulate` recomputes these arrays with the code in `python_twin/`. This takes a few seconds per figure, and the resulting PDF is the same as the one drawn from the cache. Add `--save-cache` to overwrite the files in `data/`. `make_all.py --simulate` passes `--simulate` to both scripts.

## Relation to the original figure scripts

The plotting code is taken from the original figure scripts in `python_twin/`. These are named in the docstring of each script, for example `paper_figs.py`, `tower_figs.py`, `fig3d.py` and `fig_explain.py`. Only the figure size, font sizes, panel arrangement and legend positions differ. The data, curves, markers, colours and labels are the same. The original scripts write wider figures to `../figures/`.

Two of the original scripts do not run from `python_twin/` as stored. `fig_lintest.py` and `mac2_common.py` open `lintest_*.json` and `tower_ident.json` in the working folder, whereas the files are in `results_regime/` and `results_tower/`. `sum_o4.py` opens `o4_main.json`, which is stored as `results_o4_main.json`. `fig08_fig_lintest.py` and `fig10_fig6_closure.py` read the files from where they are stored.

## Check against the paper

With Python 3.13.1 and the packages pinned in `python_twin/requirements.txt` (Matplotlib 3.11.2, NumPy 2.5.5, SciPy 1.18.1), each PDF written by these scripts is byte-for-byte identical to the corresponding file in the paper's `figures/` folder, apart from the `CreationDate` entry. The pages rendered at twice their size also agree pixel for pixel, and the text extracted from them is the same. Other versions of Matplotlib or of the fonts may change the output slightly.
