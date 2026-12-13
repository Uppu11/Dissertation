# Calibrated, Cost-Aware Rainfall Prediction (Route A)

Binary classification of `RainTomorrow` (Yes/No) on the Kaggle "Rain in
Australia" (weatherAUS) dataset, built as a deployable, calibrated,
cost-aware and explainable pipeline:

1. **Baseline** - Logistic Regression, Decision Tree, Random Forest, XGBoost,
   fixed seed (42), fixed hyperparameters (no tuning), leakage-safe
   (imputation/scaling inside the CV pipeline).
2. **Evaluation harness** - PR-AUC as the headline metric (the target is
   ~22% positive, so accuracy is misleading), plus ROC-AUC, Brier score,
   per-class recall/precision, 5-fold stratified CV mean +/- sd, and 95%
   bootstrap confidence intervals with paired model comparisons.
3. **Calibration** - three candidates are compared on the *training* data
   using out-of-fold predictions: no calibration, Platt (sigmoid) and
   isotonic. The plain model is kept unless a method lowers ECE by an amount
   whose paired-bootstrap 95% interval excludes zero (parsimony rule). On
   the real data the plain XGBoost model was kept.
4. **Cost-sensitive threshold** - decision threshold that minimises expected
   cost = C_FN*FN + C_FP*FP, chosen on training out-of-fold predictions only
   (headline FN:FP = 5:1, with a sensitivity sweep over 1:1 to 10:1).
5. **Explainability** - SHAP global summary and per-prediction explanations
   (TreeExplainer for tree models, LinearExplainer for Logistic Regression).
6. **Robustness to the split design** - the headline PR-AUC is re-measured
   with a time-ordered split and with location-held-out cross-validation.

## Headline results (real weatherAUS data, seed 42)

| Check | XGBoost PR-AUC |
|---|---|
| Random 75/25 split (test set) | 0.713 (95% CI 0.703 to 0.723) |
| Time-ordered split (train earlier, test later) | 0.690 (0.680 to 0.700) |
| Location-held-out 5-fold CV | 0.695 +/- 0.013 |

At FN:FP = 5:1 the cost-optimal threshold is 0.160: rain-day recall 0.841,
false-alarm rate 0.289. Full tables are in `out_eval/results/`.

## Files

- `rainfall_reference.py` - shared pipeline definitions (data loading, models,
  ECE, cost threshold, SHAP). Used as a library by the scripts below.
- `rainfall_eval_pack.py` - produces all baseline, calibration, cost-sweep and
  SHAP results and figures into `out_eval/`.
- `rainfall_split_robustness.py` - time-ordered and location-held-out checks.
- `rainfall_tool.py` - the deployable tool (train once, predict with a decision
  and reasons, model card). See `README2.md`.
- `app_streamlit.py` - one-page front-end over the tool.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download `weatherAUS.csv` from Kaggle ("Rain in Australia" dataset) and
place it at `data/weatherAUS.csv`. The raw CSV is not committed to this
repo (see `.gitignore`) due to file size and Kaggle's redistribution terms.

## Run

```bash
# Windows PowerShell (from the project folder, venv active):
$env:WEATHERAUS_CSV = "data\weatherAUS.csv"
$env:OUT_DIR = "out_eval"
python rainfall_eval_pack.py            # main results and figures
python rainfall_split_robustness.py     # split-robustness check

# Mac/Linux/WSL:
WEATHERAUS_CSV=data/weatherAUS.csv OUT_DIR=out_eval python3 rainfall_eval_pack.py
WEATHERAUS_CSV=data/weatherAUS.csv OUT_DIR=out_eval python3 rainfall_split_robustness.py
```

Running with no `WEATHERAUS_CSV` set falls back to a synthetic proxy dataset
purely so the scripts always run end to end - real results require the real
CSV. (`rainfall_reference.py` also runs on its own as the older Week-1 demo,
but its numbers should not be quoted; use `rainfall_eval_pack.py`.)

## Outputs

- `out_eval/results/` - baseline_metrics_ci.csv, paired_pr_auc_differences.csv,
  calibration_summary_ci.csv, cost_sensitivity_sweep.csv, operating_point_ci.csv,
  confusion_matrices.csv, shap_mean_abs.csv, shap_per_prediction_examples.csv,
  robustness_*.csv, run_info.json, results_pack_summary.md
- `out_eval/figures/` - reliability_calibration.png, pr_curve_operating_point.png,
  confusion_0.5_vs_costopt.png, shap_summary.png

## Fix log

- **2026-08-28**: Fixed a dtype-detection bug in `load_data()` - pandas
  versions that store text columns as the newer `StringDtype` (instead of
  legacy `object` dtype) caused the Yes/No -> 1/0 mapping for `RainToday`/
  `RainTomorrow` to be silently skipped, crashing later on
  `.astype(int)`. Fixed by also checking `pd.api.types.is_string_dtype`.
- **2026-12-12**: Threshold and calibration choice now use training
  out-of-fold predictions only (the test set is used once, to report);
  one headline cost ratio (5:1); one results folder (`out_eval/`);
  `rainfall_eval_pack_hers.py` renamed to `rainfall_eval_pack.py`.
- **2026-12-13**: "No calibration" added as a candidate with a parsimony
  rule; added `rainfall_split_robustness.py` (time-ordered and
  location-held-out checks).
