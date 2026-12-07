# QEF-26-0041 | Replication, version v1.0.0

This release reconstructs the historical comparison and evaluates forecasts for outcomes through September 2026. Code and results are identified by the Git tag v1.0.0. The release bundle is a portable Git repository; it has no public URL until published. To recover its history, run `git clone QEF_Code_v1.bundle QEF-code`, then in the clone run `git checkout v1.0.0`.

## Reproduce with Python 3.12.16

Install requirements.txt in an isolated environment. The scripts use CPU-based exact statevector arithmetic. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for the recorded execution environment. Commands from the project root:

    python -m pip install -r requirements.txt
    cd historical
    python qef_first_pass.py historical.csv results
    python qef_matched_pca.py historical.csv results
    python bandwidth.py historical.csv results
    python contrasts.py historical.csv results
    cd ../extension
    python fetch_inputs.py
    python qef_extension.py
    python export_monthly.py

The author package contains the exact historical.csv and three frozen extension inputs in their working locations. The code release refers to the author-supplied historical matrix by SHA-256 (3b7c1dec4ce4b75fbb609a2b57d535bc39e9b60cf707fa7426d2ea52c37e3219). Obtain this file from the author or accompanying data package for the historical reconstruction. Public downloads, dated versions and SHA-256 digests of the official files are listed in extension/sources.json. Downloads can change. The code-only Git bundle excludes third-party source files. Consult each provider's redistribution terms before making the full author package public.

## Data and outputs

Historical dates in historical.csv are predictor/forecast-origin months. Target_next_MktRF is the following month's US market excess return, percent; Target_dir = 1 for a positive return. The *_lag predictors equal the contemporaneous origin-month values. In the post-2017 analysis, all predictors are observed one or more months before origin. In the two merged extension CSVs dates are observation months. CAPE is a ratio; Rate is the annual percentage rate. Mkt-RF, SMB, HML, RMW, CMA and RF are monthly percentages; RF is retained for provenance but is not a predictor. Primary extension factors compound the provider's daily series; the parallel monthly data use the provider's published monthly factors.

historical/results includes single-split reproduction, AUC and bootstrap comparisons, six historical walk-forward blocks, the matched-PCA sensitivity and fixed scale-by-circuit scores/geometry. extension/output includes five nonoverlapping evaluation blocks per scenario, training cutoffs, predictor dates and outcome dates, all candidate tuning records, selected kernel diagnostics, source hashes and paired inference. In inference tables, intervals are pointwise. Holm families are described in the manuscript and scripts. Absolute runtimes in diagnostics are machine-dependent.
