# Replication package: The Anatomy of Out-of-Sample Forecasting Accuracy: A Shapley-Based Approach

Daniel Borup, Philippe Goulet Coulombe, David E. Rapach, Erik Christian Montes Schütte, Sander Schwenk-Nebbe.
*Journal of Applied Econometrics*, forthcoming (manuscript MS 16257).

Package version 1.0.2, November 2026 (first released September 2026; see Section 12). Maintainer: Erik Christian Montes Schütte, Aarhus University,
christianms@econ.au.dk. Corresponding author of the paper: David E. Rapach, dave.rapach@gmail.com.

This package reproduces every table and figure of the paper and its Internet Appendix from the saved
estimation artifacts, and documents how those artifacts were produced from the raw data. The heavy inputs
that are only needed to recompute the artifacts from the raw fitted models (27 GB of models plus Shapley
intermediates, 23 GB compressed) are archived separately; see "Models and heavy intermediates" below.

Method summary: the paper introduces the performance-based Shapley value (PBSV, with its global version GPBSV),
the TS-Shapley-VI, and the model accordance score (MAS), and applies them to forecasting US CPI inflation
(1990:01 to 2024:08, horizons 1, 3, 6 and 12 months, rolling window) with eight machine-learning forecasts
(principal component regression, elastic net, random forest, XGBoost, neural network, and three ensembles)
against an AR benchmark, using 117 FRED-MD series, three Michigan Surveys of Consumers indices, and inflation lags.

## 1. Quick start

Requirements: Python 3.9.x and Poetry (https://python-poetry.org). No Anaconda, no GPU, no compiler.

    poetry env use 3.9
    poetry install
    poetry run python -c "import anatomy, numpy, pandas, sklearn, seaborn, openpyxl, xlrd; print('env OK', anatomy.__version__)"

    poetry run python tools/run_all_tier1.py          # Tier 0 + Tier 1: every table and figure, about 1 to 2 minutes
    poetry run python tools/check_package.py          # integrity checks of the package itself

Without Poetry: `python3.9 -m venv .venv`, activate it, then `pip install -r env/requirements.txt ./packages/anatomy`
and run the same commands with `python` instead of `poetry run python`.

Outputs land in `outputs/`: `tables/` (CSV and LaTeX snippets), `Figures/` (PDF/PNG under exactly the relative
names the LaTeX sources include, so `outputs/Figures` can be placed next to `Anatomy.tex` and
`AnatomyInternetAppendix.tex` as is), `tier0_published_numbers.txt`, `runtimes.txt`, `summary_*.json`.
To compare the regenerated tables and figure lists with the LaTeX sources of the paper:

    poetry run python tools/verify_tables.py --paper <path>/Anatomy.tex --ia <path>/AnatomyInternetAppendix.tex

## 2. What can be reproduced, and at what cost

| Tier | What | Needs | Runtime (authors' machine) | Expectation |
|---|---|---|---|---|
| 0 | Read the published numbers from the saved artifacts (RMSE ratios, MAS) | this package | seconds | required |
| 1 | Regenerate all 4 tables and 32 figure files of the paper and Internet Appendix from the saved artifacts | this package | 1 to 2 minutes | required |
| 1.5 | Recompute the MAS Monte Carlo p-values (1,000,000 draws per cell, seeded) and the referee robustness variants | this package | about 1 hour | required |
| S | Rerun the simulation studies of Internet Appendix Sections A.4 and A.7 | this package | hours; the sim1 study is the heavy one (budget a day) | required |
| G | Recompute the in-sample GPBSV inputs of Internet Appendix Table A.3 | this package + 16 cores | about 2.5 weeks | optional; the aggregated intermediates are shipped |
| 2 | Recompute the Shapley/GPBSV bundles from the raw fitted models | + the models archive (Zenodo) + TensorFlow/shap | days, large RAM | optional; documented |
| 3 | Refit every forecasting model from the data | + the archival Python 3.7 environment; cluster-scale compute | weeks | not expected; documented only |

Tiers 0, 1, 1.5 and S never need the heavy archive: every intermediate they read is in this repository
(about 65 MB, largest file 7.7 MB).

## 3. Repository structure

    README.md, readme.txt              this file (readme.txt: plain-ASCII copy for the JAE Data Archive)
    LICENSE, CITATION.cff              MIT license for the code; citation metadata
    pyproject.toml, poetry.lock        the pinned Python 3.9 environment (Poetry); poetry.toml keeps the venv in-project
    env/                               requirements.txt (pip form of the lock), historical requirements_*.txt snapshots
                                       of the estimation environments, pyproject-refit-py37.toml (archival Tier-3 env)
    packages/anatomy/                  the authors' Python package `anatomy` v0.1.6 (PBSV/GPBSV, TS-Shapley-VI, MAS),
                                       installed as a path dependency; also on PyPI (`pip install anatomy`)
    Code/V002/                         the empirical pipeline (see Section 5); run with the working directory set to
                                       Code/V002 because the scripts use ../../Results and ../../Data
      _cache/                          the 2024-10-05 data vintage as pickled DataFrames (authoritative inputs, Section 4)
      _runs/20241005_091334/config.json  the exact configuration of the forecasting run behind the paper
    Data/                              Variable_list_CPI.xlsx (variable metadata); Data/csv/ plain-text copies of the caches and Excel inputs
    Results/Updated CPI 3/             saved artifacts of the paper's run (Section 6) and the authors' reference figures
    Models/README.md                   how to obtain and place the raw fitted models (Zenodo) for Tiers 2 and 3
    revision/simulations/              simulation studies (Internet Appendix A.4 and A.7): scripts/revision/*.py and the
                                       committed reference outputs in outputs/
    revision/mas_referee_response/     MAS robustness variants and the in-sample GPBSV pipeline (Table A.3), with outputs/
    tools/                             run_all_tier1.py, verify_tables.py, check_package.py, export_data_csv.py, extract_y_base.py,
                                       make_readme_txt.py
    outputs/                           created by the tools (empty in the repository)

## 4. Data

All data are monthly. Preprocessing is done by `Code/V002/data.py` (FRED-MD transformation codes as in McCracken and
Ng (2016), three-month moving-average terms, twelve inflation lags) and `models.py`. The `DataCacher` class in
`data_cacher.py` reads the pickled snapshots in `Code/V002/_cache/`; if a snapshot were missing it would try to
download the series again, so the ten cache files must stay in place (seven of them are `None` placeholders for
loaders that exist in `data.py` but are not used by the paper).

| Dataset | Role | Source and license | In this package |
|---|---|---|---|
| FRED-MD, vintage downloaded 2024-10-05 (126 columns; 117 series used as predictors, CPI-U all items `cpiaucsl` is the target) | predictors and target | McCracken and Ng (2016), Federal Reserve Bank of St. Louis, https://research.stlouisfed.org/econ/mccracken/fred-databases/. Public. The historical monthly vintage files are the reference; the "current" download link used by `data.py` no longer serves this vintage | `Code/V002/_cache/get_fred_md_raw.bin` (raw), `get_fred_md.bin` (transformed); plain-text copies `Data/csv/fred_md_raw_2024-10-05.csv`, `Data/csv/fred_md_transformed_2024-10-05.csv` |
| University of Michigan Surveys of Consumers: index of consumer sentiment (`soc_ics`), index of consumer expectations (`soc_ice`), index of current economic conditions (`soc_icc`), retrieved 2024-10-05 from the public tables `tbmics.csv` and `tbmiccice.csv` | three predictors | Surveys of Consumers, Survey Research Center, University of Michigan; copyright The Regents of the University of Michigan; source: sca.isr.umich.edu, retrieved 2024-10-05 (https://data.sca.isr.umich.edu, free download, no registration). The usage agreement restricts redistribution of the data; the three aggregate index series are included here only as a small archival copy so that the exact input vintage can be verified, with attribution; the Surveys of Consumers (umich.soc@umich.edu) inspected this archival copy and confirmed in September 2026 that its inclusion with this attribution is acceptable. A fresh download of the public tables reproduces the series up to historical revisions, since the tables are living files | `Code/V002/_cache/get_soc.bin`; plain-text copy `Data/csv/soc_2024-10-05.csv` |
| `Data/Variable_list_CPI.xlsx` | variable names and groups used in tables and figures | authors' own metadata | yes; plain-text copy `Data/csv/Variable_list_CPI.csv` |
| `Code/V002/rec.xlsx`: NBER-based US recession indicator `USREC`, monthly, 1854-12 to 2022-04 | recession bars in the CDSE figures (Internet Appendix Figures A.17 to A.24) | FRED series USREC, Federal Reserve Bank of St. Louis, based on NBER business cycle dates. Public | yes; plain-text copy `Data/csv/rec_USREC.csv` |

`tools/export_data_csv.py --check` verifies that the CSV copies are identical to the pickled caches and the Excel files. Internet
Appendix Table A.1 lists 118 FRED-MD abbreviations; `s&p:indust` is listed but is not present in the 2024-10-05
vintage, so 117 FRED-MD series enter the models (`tools/verify_tables.py` reports this comparison).

## 5. Code and the exhibit map

Files on the result path in `Code/V002/`: `data.py`, `data_cacher.py` (inputs); `models.py`, `library.py`,
`shap_algos.py` (model definitions and helpers); `pred_rev.py` (forecasting run, Tier 3, and `perf_raw` from the
forecasts); `iml_rev_ishapley.py` (in-sample Shapley values, Tier 2); `iml_rev.py` (GPBSV, TS-Shapley-VI, MAS,
all figures, Tiers 1 and 2). `iml_rev.py` also contains
legacy functions from earlier versions of the project (`rankdiffs2`, `rankdiffs`, `_fix`, `plot`, `convergence`,
`quadrant_plot_w_old`, `normed_rank_diffs_tlb`) that read result folders which no longer exist; the exhibit path
uses only the functions named in the table below. `normed_rank_diffs_tlb2` ends in a `breakpoint()` call for
interactive inspection; the driver disables it with `PYTHONBREAKPOINT=0`.

| Exhibit | Generated by | Inputs | Output of `tools/run_all_tier1.py` |
|---|---|---|---|
| Paper Table 1, MAS with significance | `iml_rev.rankdiffs2_w(h, a=2/3, n_mc_sims=1000000)` (signed-rank Monte Carlo, results cached in `Results/Updated CPI 3/MAS/rankdiffs2_w_h*_mc1000000_a0.67.pickle`), assembled as in `iml_rev.normed_rank_diffs_tlb2(2/3)` | `shapleys_h{1,3,6,12}_upd.bin` | `outputs/tables/table1_mas.csv`, `.tex` (identical to `MAS/wmas_a0.67.xlsx`, `wmas_pval_a0.67.xlsx`) |
| Paper Figure 1 and IA Figures A.10 to A.16, GPBSV vs TS-Shapley-VI per forecast | `iml_rev.plot_pbsv_vs_isvi()` | `shapleys_h*_upd.bin` | `outputs/Figures/PBSV-vs-TSVI/oospbsv-vs-isvi-<model>-rmse.pdf` (8 files; the zoomed two-horizon variants go to `outputs/Figures/extra/`) |
| Paper Figure 2, MAS quadrant plot | `iml_rev.quadrant_plot_w()` | `perf_raw.pickle`, `MAS/wmas_a0.67.xlsx` | `outputs/Figures/MAS/quadrant_plot_all_mas2_w.pdf` |
| IA Table A.2, RMSE of the AR benchmark and RMSE ratios with Diebold-Mariano significance | `perf_raw.pickle`, produced by `pred_rev.read_multiple()` from the forecasts in `ys_upd.bin` (Newey-West lag h) | `ys_upd.bin` | `outputs/tables/tableA2_rmse.csv`, `.tex` |
| IA Table A.3, MAS based on TS-Shapley-VI vs in-sample GPBSV | `revision/mas_referee_response/compute_insample_gpbsv_v5.py` (in-sample GPBSV by subsampling, about 2.5 weeks) then `mas_referee_variants.py --include-insample-gpbsv` then `make_paper_vs_isgpbsv_table.py` | `shapleys_h*_upd.bin`, `outputs/insample_gpbsv_v5/insample_gpbsv_h*_v5.bin` (shipped) | `outputs/tables/tableA3_insample_gpbsv_mas.csv`; the shipped `mas_is_oos_gpbsv_v5_a0.67_mc1000000.tex` |
| IA Table A.1, FRED-MD variable list | documentation | `Data/Variable_list_CPI.xlsx`, the cache columns | `outputs/tables/tableA1_predictor_list.csv` (cache columns), `tableA1_predictors_in_models.txt` (the 121 grouped predictors of the Shapley decompositions: 117 FRED-MD, 3 Michigan indices, the inflation-lag block) |
| IA Figures A.17 to A.24, cumulative difference in squared errors (CDSE) with predictor contributions | `iml_rev.plot_cumsse()` | `ys_upd.bin`, `shapleys_h*_upd.bin`, `y_base_nn_h*.csv`, `Code/V002/rec.xlsx` (NBER recessions) | `outputs/Figures/cumsse-<model>-vs-base-upd.pdf` (8 files) |
| IA Section A.4, convergence of the GPBSV in the number of Monte Carlo permutations (Figures for DGPs 1 to 3, expanding and rolling) | `revision/simulations/scripts/revision/run_gp_bsv_convergence_bands.py` (Tier S) | simulated data (seeded) | copied from `revision/simulations/outputs/convergence_bands/convergence_bands_overlay_{friedman1,polynomial,threshold}_{expanding,rolling}.png` to `outputs/Figures/simulation/convergence_dgp{1,2,3}_{expanding,rolling}.png` |
| IA Section A.7, in-sample importance vs GPBSV for the structural-break, persistent-noise and proxy-break DGPs (OLS, elastic net, random forest) | `run_sim1_trap_dgps.py` then `postprocess_sim1_paper.py` then `build_sim1_referee_three_dgp_figures.py` (Tier S) | simulated data (25 seeds, seeded) | copied from `revision/simulations/outputs/sim1_master_out/referee_outputs/three_dgp_figures/.../fig_importance_vs_gpbsv_avg_<model>.pdf` to `outputs/Figures/simulation/sim1-importance-vs-gpbsv-avg-{break,persistent,proxy}-{ols,enet,rf}.pdf` |
| In-text numbers (RMSE ratios, MAS range, robustness of the MAS to alpha in [0.5, 0.75]) | `perf_raw.pickle`; `mas_referee_variants.py --include-sensitivity` | as above | `outputs/tier0_published_numbers.txt`, `outputs/mas_referee_variants/` (Tier 1.5) |

The driver redirects the plotting functions' `savefig` calls into `outputs/` and never rewrites the tracked
artifacts. The scripts write figure files under slightly different names than the LaTeX sources include
(`Figures/PBSV-iShapley/` vs `Figures/PBSV-vs-TSVI/`, `_upd` vs `-upd`); the driver applies the renaming.
Supplementary scripts kept from the revision but not behind a published exhibit: `run_sim2_ape_oob_comparison.py`
(comparison with average partial effects and out-of-bag importance; its outputs are in `outputs/sim2/`),
`run_sim1_insample_gpbsv.py` and `run_sim1_mas_is_vs_oos_gpbsv.py` (in-sample vs out-of-sample GPBSV in the
simulations), `simulation_2/Main.py` and `pbsv_convergence_with_bands.py` (earlier versions), and
`iml_rev.anatomize_convergence` / `iml_rev.convergence` with `pbsv_convergence_h*.bin` (empirical convergence diagnostics).

## 6. Intermediate data shipped with the package

Every intermediate below is the output of a documented script. They are shipped so that verification can proceed
without the multi-day recomputations (Tiers 2 and 3) and the multi-week in-sample GPBSV computation (Tier G).

| File(s) | Generated by | Content |
|---|---|---|
| `Results/Updated CPI 3/ys_upd.bin` | `iml_rev.get_ys()` from the fitted models (Tier 3 output) | realized inflation and the out-of-sample forecasts of every model, 416 months per horizon |
| `Results/Updated CPI 3/perf_raw.pickle`, `perf_raw.xlsx` | `pred_rev.read_multiple()` | RMSE, RMSE ratio, Clark-West and Diebold-Mariano p-values per model and horizon |
| `Results/Updated CPI 3/shapleys_h{1,3,6,12}_upd.bin` (7.7 MB each) | `iml_rev.anatomize(h)` (Tier 2), which consumes `anatomy_h*_upd.bin` from `iml_rev.estimate(h)` and `ishapley_h*_upd.bin` from `iml_rev_ishapley.estimate(h)` | GPBSV decompositions of the RMSE (overall and per year), out-of-sample and in-sample Shapley values, the two variable-importance measures |
| `Results/Updated CPI 3/y_base_nn_h{1,3,6,12}.csv` | `tools/extract_y_base.py` from `ishapley_h*_upd.bin` | average base value of the two neural networks per period, used by the CDSE figures (this replaces reading the 1.7 GB `ishapley` files) |
| `Results/Updated CPI 3/MAS/rankdiffs2_w_h*_mc1000000_a0.67.pickle`, `wmas_a0.67.xlsx`, `wmas_pval_a0.67.xlsx` | `iml_rev.rankdiffs2_w`, `iml_rev.normed_rank_diffs_tlb2` | MAS Monte Carlo results (1,000,000 draws) and the MAS table with p-values (the `mc10000_a0.50` pickles are an earlier calibration) |
| `Results/Updated CPI 3/pbsv_convergence_h*.bin` | `iml_rev.anatomize_convergence(h)` | empirical convergence diagnostics (supplementary) |
| `Results/Updated CPI 3/Figures/` | the plotting functions | the authors' reference figures, as generated |
| `revision/mas_referee_response/outputs/insample_gpbsv_v5/insample_gpbsv_h*_v5.bin` (34 KB each) and CSVs | `compute_insample_gpbsv_v5.py` | aggregated in-sample GPBSV per predictor and model (Tier G output) |
| `revision/mas_referee_response/outputs/mas_*` and `sensitivity_20260611/` | `mas_referee_variants.py` | MAS variants, in-sample GPBSV MAS (Table A.3), alpha sensitivity, equal-weight variants |
| `revision/simulations/outputs/` | the Tier S scripts | reference outputs of the simulation studies (figures, per-seed CSVs, summaries) |

## 7. Computing environment

Language: Python 3.9 (the authors used 3.9.13). Package manager: Poetry; `poetry.lock` is the authoritative list
of versions (numpy 1.22.0, pandas 1.1.5, scikit-learn 0.24.1, xgboost 1.3.3, scipy 1.10.0, statsmodels 0.14.0,
matplotlib 3.6.3, seaborn 0.12.2, openpyxl 3.1.0, xlrd 1.2.0, joblib 1.2.0, tqdm 4.64.1, anatomy 0.1.6).
`xlrd` is pinned at 1.2.0 as in the original environment (2.x dropped `.xlsx` support under pandas 1.1.5).
`env/requirements_*.txt` are the recorded package lists of the estimation environments (provenance).

Operating system: developed and run on Windows 11; all Python code is OS-independent, and Tiers 0 and 1 and the
reduced-configuration simulations were also run on Linux (Ubuntu, Python 3.9.23) while assembling this package. The one Windows-only file is the PowerShell orchestrator
`revision/mas_referee_response/run_pipeline_h3h6h12.ps1` (a convenience wrapper; the Python commands it runs are
listed inside it). Figures request the Arial font; where it is absent matplotlib falls back to DejaVu Sans, which
changes the typography but not the content.

Hardware and runtimes: the revision-stage artifacts (MAS Monte Carlo, in-sample GPBSV, simulations) were produced
on an AMD Ryzen 9 7950X (16 cores, 32 threads), 64 GB RAM, Windows 11; the forecasting run (Tier 3) and the
Shapley computations (Tier 2) ran on Sander Schwenk-Nebbe's Linux workstation (the `/FAST_STORE` storage referenced in
`pred_rev.py`), in October 2024 (run id `20241005_091334`). Tier 0 plus Tier 1 take about one to two minutes; `tools/run_all_tier1.py` appends measured
times to `outputs/runtimes.txt`. Tier 1.5 (MAS Monte Carlo, 1,000,000 draws per cell, seed 20260602 in
`mas_referee_variants.py`) takes about one hour. Tier S: the convergence-band study takes hours; the sim1 study
(25 seeds, three DGPs, three models, 400 Shapley iterations) takes up to a day; `--smoke` runs reduced
configurations in minutes. Tier G is memory-bandwidth-bound and takes about 2.5 weeks on the machine above.
No GPU is needed for any tier.

Randomness: the forecasting run uses seed 43210 (`_runs/20241005_091334/config.json`); the simulation scripts
and `mas_referee_variants.py` seed their generators. `iml_rev.rankdiffs2_w` draws from the unseeded global numpy
generator, so a recomputation with `override=True` reproduces the cached MAS values and p-values to the reported
precision but not bit for bit; the seeded independent recomputation in `mas_referee_variants.py` ("Current" block)
is the reference for Table 1.

## 8. Tier 1.5, Tier S and Tier G commands

    poetry run python tools/run_all_tier1.py --tier 1.5          # MAS Monte Carlo recompute + variants -> outputs/mas_referee_variants
    poetry run python tools/run_all_tier1.py --tier S --smoke    # simulations, reduced configurations (minutes)
    poetry run python tools/run_all_tier1.py --tier S            # simulations, full configurations (hours)

Through the driver, Tier S writes to `outputs/simulations/` (convergence bands, the sim1 scenario folders with
their paper post-processing, and the three-DGP figure set) and leaves the committed reference outputs in
`revision/simulations/outputs/` untouched. Note that `build_sim1_referee_three_dgp_figures.py` reads the scenario
folders from the committed location (hard-coded in the script), so the figure set it writes is always built from
the reference scenario outputs. The authors ran the scripts in place, from `revision/simulations/`:

    poetry run python scripts/revision/run_gp_bsv_convergence_bands.py
    poetry run python scripts/revision/run_sim1_trap_dgps.py
    poetry run python scripts/revision/postprocess_sim1_paper.py
    poetry run python scripts/revision/build_sim1_referee_three_dgp_figures.py --clean

which rewrites `revision/simulations/outputs/`; compare with the committed reference outputs with `git diff` and
restore them with `git checkout -- revision/simulations/outputs`. The convergence figures (Internet Appendix
Figures A.1 to A.6) can be redrawn from the committed `summary_pbsv_*.csv` files without rerunning the simulations:

    poetry run python scripts/revision/run_gp_bsv_convergence_bands.py --replot-only

Tier G (in-sample GPBSV, Table A.3 inputs), from the package root:

    poetry run python revision/mas_referee_response/compute_insample_gpbsv_v5.py --horizons 1 3 6 12
    poetry run python revision/mas_referee_response/mas_referee_variants.py --include-insample-gpbsv --n-sims 1000000
    poetry run python revision/mas_referee_response/make_paper_vs_isgpbsv_table.py

Not included: the forecast-loss workbooks and the `create_tables.py` / `mhspa.R` route of the original submission,
which covered a shorter out-of-sample sample (2000:12 to 2021:07). No published exhibit is computed from them; the
published Table A.2 comes from `perf_raw.pickle` / `ys_upd.bin` (1990:01 to 2024:08). They are available from the
authors on request.

## 9. Models and heavy intermediates (Tiers 2 and 3)

The raw fitted models (`Models/20241005_091334.7z`, 7.2 GB compressed, 27.4 GB unpacked: four horizons times
416 per-period model files) and the Tier-2 intermediates (`anatomy_h{1,3,6,12}_upd.bin`, about 1.2 GB each;
`ishapley_h{1,3,6,12}_upd.bin`, about 1.7 GB each; the window caches of the in-sample GPBSV computation) are
archived on Zenodo: DOI 10.5281/zenodo.22877061 (https://doi.org/10.5281/zenodo.22877061). `Models/README.md` gives the SHA-256 checksums, where to place
each file, and the environment variable `IML_MODELS_DIR` that `iml_rev.py` and `iml_rev_ishapley.py` read
(default `../../Models` relative to `Code/V002`, i.e. the extracted archive in `Models/20241005_091334/`).

Tier 2 additionally needs `tensorflow==2.5.0` and `shap==0.42.1`, which are not in `pyproject.toml` because
TensorFlow 2.5 pins numpy below 1.20 and Poetry's resolver rejects the combination; the authors installed them into
the same environment with `poetry run pip install "tensorflow==2.5.0" "shap==0.42.1"` (pip only warns). Sequence:
`iml_rev_ishapley.estimate(h)`, `iml_rev.estimate(h)`, `iml_rev.anatomize(h)` for each horizon.

Tier 3 (`pred_rev.run_pred()` with `_runs/20241005_091334/config.json`) was run with Python 3.7.9
(`env/pyproject-refit-py37.toml`, `env/requirements_iml.txt`) on a cluster-scale machine; `pred_rev.py` still
contains the estimation machine's storage paths (`/FAST_STORE/IML_MODELS`), left as documentation of the original run.

## 10. Verifying this package

    poetry run python tools/check_package.py --load-artifacts     # required files, paths, attribution, secrets, encoding, syntax, sizes, manifest, pickles
    poetry run python tools/run_all_tier1.py --audit              # regenerate everything and log every file read (outputs/file_usage.txt)
    poetry run python tools/verify_tables.py --paper Anatomy.tex --ia AnatomyInternetAppendix.tex

`MANIFEST_sha256.txt` lists the SHA-256 of every file in the package (text files hashed with LF line endings);
`python tools/check_package.py --write-manifest` rewrites it from the files tracked by git. The Zenodo archive
carries its own `SHA256SUMS.txt`.

## 11. License, citation, authorship

Code: MIT License (`LICENSE`); the `anatomy` package carries its own MIT license (copyright Sander Schwenk-Nebbe).
Data: FRED-MD is public (Federal Reserve Bank of St. Louis); the Michigan Surveys of Consumers series are
redistributed here as a small archival copy for replication purposes with the attribution requested by the source:
Surveys of Consumers, Survey Research Center, University of Michigan; copyright The Regents of the University of Michigan; source: sca.isr.umich.edu, retrieved 2024-10-05.

Please cite the paper (see `CITATION.cff`):
Borup, D., Goulet Coulombe, P., Rapach, D. E., Montes Schütte, E. C., and Schwenk-Nebbe, S. (forthcoming).
The Anatomy of Out-of-Sample Forecasting Accuracy: A Shapley-Based Approach. *Journal of Applied Econometrics*.

The code was written by the authors. The replication package (export, documentation, driver and verification
tools) was assembled by Erik Christian Montes Schütte with the assistance of Claude (Anthropic) for the documentation
and the verification scripts.

## 12. JAE Data Archive deposit and version history

The deposit in the Journal of Applied Econometrics Data Archive (ZBW Journal Data Archive) consists of this
readme (`readme.txt`), the five plain-text data files in `Data/csv/` (also uploaded individually) and the
complete package as one ZIP file, identical to the source archive of GitHub release v1.0.2 of
https://github.com/Christianmontes/anatomy_of_out_of_sample_forecast_accuracy. The ZIP keeps the folder structure,
which the scripts rely on. The raw fitted models and heavy intermediates (Tiers 2 and 3) are not part of the
deposit; they are on Zenodo (Section 9).

| Version | Date | Changes |
|---|---|---|
| 1.0.0 | 2026-09-24 | package as submitted with the final revision |
| 1.0.1 | 2026-09-25 | Michigan Surveys of Consumers attribution as requested by the source |
| 1.0.2 | 2026-11 | figure labels aligned with the accepted paper: GPBSV instead of PBSV in the legend of Figure 1 and Internet Appendix Figures A.10 to A.16 (whose axis tick labels now keep the leading zero) and on the vertical axis of Figures A.1 to A.6 (figures redrawn from the saved results, no number changed); plain-text copies of the two Excel inputs; `--replot-only` option for the convergence figures; `--write-manifest` option for `tools/check_package.py`; this section |
