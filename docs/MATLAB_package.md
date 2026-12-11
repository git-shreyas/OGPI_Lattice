# OGPI_Lattice: operator-guided identification of nonlinear steel lattice dynamics (simulation study)

Mathematical, simulation-only study. No experimental data. The verified core is physics-informed
model-based identification (not a neural network): local bar + friction-type Bouc-Wen joint operators
assembled into the lattice equations (`f = B(u)'N`), implicit Newmark time operator, Levenberg-Marquardt in log space.

## Run
```matlab
cd OGPI_Lattice
ogpi_selftest            % 7 checks, ~2 s
ogpi_run_all('quick')    % smoke test (minutes; E2 is the slow part on one core)
ogpi_run_E1; ogpi_run_E4; ogpi_run_E3; ogpi_run_E5(30); ogpi_run_E6   % individual studies
ogpi_make_figures
```
`ogpi_run_all('full')` needs the Parallel Computing Toolbox (hours otherwise). In MATLAB Online run studies one at a time.

## Studies
| | Objective | Result (see `../results/ogpi_results_summary.png`) |
|---|---|---|
| E1 | Fisher information / CRLB versus activation ratio rho; scaling law | Joint parameters unidentifiable for rho < ~1, identifiable for rho > 1.5. std(ln F_y) slope -2.6 (n=2), -4.1 (n=4) vs predicted -2, -4 |
| E2 | Monte Carlo identification vs linear-elastic model | Hysteretic model held-out error ~3e-3 (rho=2,5); linear model ~0.5 |
| E3 | First-order bias formula | Within 1-3 % for small perturbations (rho=2, springs 1e2-1e3 N/m); degrades to 15-40 % (1e4-3e4) and ~3x overprediction at the largest rho=0.75 case |
| E4 | Greedy D-optimal sensor placement vs exhaustive search | Ratio 1.0000 in all 9 cases (rho 0.5/1/2, k=3/4/5) |
| E5 | Regime-guided staged vs simultaneous fitting | 28/30 vs 20/30 successful fits (Python twin) |
| E6 | Data-driven regime detection (MAC of deviatoric response) | Three regimes: rho {0.1,0.2}, {0.35-0.75}, {1-8}; boundary between 0.75 and 1 matches the E1 transition |

O2 (`ogpi_O2_identifiability`) combines E1 and E6 into three pass/fail claims; `nbw < 0` selects the Dahl joint law (exponent -nbw).


## Python twin and neural closure
`../python_twin/` holds the numba twin, the neural-closure experiment (figure `../results/ogpi_O4_closure.png`) and the soft-penalty PINN baseline in JAX (figure `../results/ogpi_O4_softpinn.png`). Python only; not ported to MATLAB.

## Verification status
Executed in MATLAB R2026b (MATLAB Online) and agreeing with the Python twin:
* Self-test 7/7 (also after adding the Dahl joint law).
* E1 (quick grid and full grid), O2 (Bouc-Wen n=2; Dahl i=1,2: scaling slope, null-space alignment, MAC clustering, record-length map at T = 1 and 8 s).
* E3 (reduced grid): rho = 0.75 with springs 1e2 and 1e3 N/m (deviations 1.0 %, 7.2 %); rho = 2 with 1e2, 1e3 and 1e4 N/m (0.9 %, 2.8 %, 15.3 %). The remaining 5 grid points of the 10-case grid were not completed in MATLAB.
* E4: all 15 cases (rho 0.5, 0.75, 1, 2, 4; k = 3, 4, 5): greedy/optimum = 1.0000.
* E6 and `ogpi_make_figures` (E1 figures).

Python twin only (not completed in MATLAB):
* E2 (Monte Carlo identification) and E5 (staged vs simultaneous fitting). Two attempts to run E5 in MATLAB Online dropped the browser session after 3-7 minutes; E2 was never completed there either. These need a desktop MATLAB (ideally with the Parallel Computing Toolbox) or a more stable session.
* The MATLAB E4 file had two MATLAB-only bugs (N-D broadcasting; missing rho values) and `ogpi_make_figures` had one (`\'` in a string and `exist('figures','dir')` matching a folder on the path), all fixed in this version.
