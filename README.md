# Evidence-gated qualification of quantum methods in safety-critical engineering

This release contains the experiments used to assess nine battery, bearing and power-grid tasks. It provides the inputs, model definitions and commands for evaluating the first unmet requirement in each task. The primary results are the task-level gate paths, the battery warning horizons, the nominal intervention frontier and the transmission-switching register counts.

## Numerical analyses

Use Python 3.13.5 with the packages in `requirements-analysis.txt`. Run the commands from the repository root.

```shell
python -m pip install -r requirements-analysis.txt
python recalculate.py --output results
python gate_evidence.py --tables results
python cluster_horizons.py --output results
python fold_dependencies.py --output results
python pglib_counts.py --output results/S6_raw_PGLib_counts.csv
python rerun_rts.py --output results/rts
```

| Analysis | Inputs and calculation | Result to check |
|---|---|---|
| Battery endpoints | Join source test IDs across endpoint definitions and fold assignments | 225 historical tests, of which 165 have observable critical-rise outcomes |
| Battery warning | Evaluate held-out predictions and alarm episodes at fixed thresholds | Zero primary and strict feasible horizon for the three principal models |
| Sampling uncertainty | Resample complete test IDs within each outer fold, conditioning on the five saved seed-42 predictors and thresholds | 2,000 draws, seven horizons and one-sided pointwise bounds |
| Intervention selection | Enumerate all 4,096 subsets in the 12-by-139 incidence matrix | Maximum coverage at budgets 1–5 is 68, 106, 122, 138 and 139 |
| Bearing degradation | Recompute within-bearing rank scores and compare bearings at their common initial age | 104 pairs with distinct remaining durations out of 105 pairs; elapsed-time scores tie at that age |
| Power networks | Rerun the DC contingency calculations and reconstruct register counts from pinned MATPOWER cases | 213 contingencies and 36 instance-by-precision counts |

`inputs/` contains the development observations, retained predictions, fitted quantities, split assignments and network cases required by these commands. `input_sha256.csv` identifies the supplied inputs by path, size and checksum. `expected/` contains selected reference outputs. Section-specific source records for propagation and placement support the gate ledger. The current configurations retain the numerical decision rules. The original protocol files are available under tag v1.0.0.

## Battery models and alarm controllers

Use a separate Python 3.9.20 environment with `requirements-model.txt`. The reference feature calculations used PyTorch 2.7.1 with CUDA 12.8 and eight CPU threads. The batch-one timing entry point requires a CUDA device. The reported measurement used an NVIDIA GeForce RTX 5070 Ti.

```shell
python -m pip install -r requirements-model.txt
python refit_t1.py --output results/refit
python check_quantum_maps.py --output results/circuits
python replay_controllers.py --output results/controllers
python time_trained_ca.py --output results/local_timing
```

The training entry point starts from 945 stored windows and fixed encoder intermediates. It regenerates reservoir features and fits the monitored reservoir, the trigonometric baseline and a gradient-boosted survival model on experiment-disjoint folds. It compares 43,757 probabilities, thresholds and alarm decisions with the retained records. The independent circuit check evaluates three eight-qubit maps on 100 inputs. The controller replay calibrates thresholds from frozen cross-fitted score streams and checks 1,980 held-out outcomes.

Timing covers the encoder, density simulation, training-set standardization, trained survival head and return of seven cumulative risks to host memory. The reference p95 of 98.055 ms comes from 200 synchronized calls following 50 warm-ups on one prepared window. Local timing depends on the machine and workload. `expected/T1_trained_latency.json` fixes the measurement used in the published gate decision.

## Original inputs and exact switching benchmarks

The experimental battery workbooks come from [Lin et al., Mechanically Induced Thermal Runaway for Li-ion Batteries](https://data.mendeley.com/datasets/sn2kv34r4h). Download the Excel collection and check its filenames and checksums against `source_workbook_sha256.csv`. With the numerical-analysis environment, create an output directory and run:

```shell
python raw_crt.py --excel-dir "PATH_TO_EXCEL_DIRECTORY" --output results/S1_raw_CRT.csv
```

This command reconstructs the critical-rise endpoints from source measurements. The prediction and alarm commands above start from stored windows or score streams. The historical solver runtimes, numerical fidelity checks and robustness records retain the protocols under which they were measured.

The optional Julia switching experiments use the pinned packages in `grid/Manifest.toml`. From the repository root, run the two stages in order. The second reads baseline and single-switch results from the first. The full solver repeats can take substantial time.

```shell
julia --project=grid -e "using Pkg; Pkg.instantiate()"
julia --project=grid grid/run_g0_g1.jl
julia --project=grid grid/run_g2.jl
```

## Data attribution

- Battery windows, features and experimental labels are derived from the Mendeley Data record by Lianshan Lin, Hsin Wang, Jianlin Li, Loraine Torres-Castro, Yuliya Preger and Valerio De Angelis, distributed under CC BY 4.0. The derived inputs retain the source-test grouping. [Mendeley Data](https://data.mendeley.com/datasets/sn2kv34r4h)
- The bearing features derive from the XJTU-SY run-to-failure data. B. Wang, Y. Lei, N. Li and N. Li, *IEEE Transactions on Reliability* 69, 401–412 (2020). [Source study](https://doi.org/10.1109/TR.2018.2882682)
- The transmission-switching inputs use PGLib-OPF v23.07. The case files and their CC BY 4.0 license are in `inputs/pglib/`. [Pinned source](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3)
- The RTS-GMLC network data are credited to DOE/NREL/ALLIANCE. The source data and the accompanying use and attribution terms are in `inputs/RTS/`. [RTS-GMLC](https://github.com/GridMod/RTS-GMLC)

Version 1.1.0 of the software is archived on [Zenodo](https://doi.org/10.5281/zenodo.24996214). The study data are available in [Harvard Dataverse](https://doi.org/10.7910/DVN/EFDYGP). The software license is in `LICENSE`, and software citation metadata are in `CITATION.cff`.
