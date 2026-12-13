# Deployable, Calibrated, Cost-Aware Rain Tool

This is the tool stage: turning the validated pipeline (4-model baseline, PR-AUC harness,
calibration check, cost-sensitive threshold, per-prediction SHAP - see `README.md` and
`rainfall_reference.py`) into an actual **deployable tool**. `rainfall_tool.py` trains once, saves
a single self-describing model artifact, and `RainTool.predict()` answers one day's weather with a
probability, a cost-based decision, and the top-3 SHAP reasons - the same function the
CLI and the Streamlit page both call.

## What's in this folder

- `rainfall_tool.py` - the deployable tool: `train_and_save()`, `RainTool.predict()` /
  `predict_batch()`, model card writer, CLI. Seed 42, leakage-safe, same pipeline as the evidence pack.
- `app_streamlit.py` - a minimal one-page front-end over `RainTool.predict()`.
- `days.csv` - example batch input (4 days).
- `requirements.txt`, `.gitignore`

Produced by running the tool on the **real** weatherAUS data (not committed, see Data below):

- `MODEL_CARD.md` - auto-generated; documents intended use, what's in the artifact, the operating
  point, global drivers, and limitations.
- `sample_prediction.json` - one worked prediction (input + full decision object).
- `batch_scored_example.csv` - the 4 days in `days.csv`, scored end-to-end.
- `model/rain_tool.joblib` - the trained artifact (git-ignored - regenerate with `train`, don't commit
  a binary to the repo).

## Data

[Kaggle "Rain in Australia" (weatherAUS.csv)](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package).
Download it yourself and place it at `data/weatherAUS.csv` (git-ignored, not redistributed here).

## Setup

```
cd path\to\rainfall_project_package        # PowerShell
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(Mac/Linux: `source venv/bin/activate`)

## Run

```
# 1. Train: fits 4 models, picks best by CV PR-AUC, chooses between no calibration / Platt /
#    isotonic on training out-of-fold ECE, derives the cost threshold, saves ONE artifact
#    + a model card. Point at your real CSV:
$env:WEATHERAUS_CSV="data\weatherAUS.csv"; python rainfall_tool.py train      # PowerShell
WEATHERAUS_CSV=data/weatherAUS.csv python3 rainfall_tool.py train             # Mac/Linux

# 2. One worked prediction (built-in wet-day example) -> sample_prediction.json
python rainfall_tool.py predict --example

# 3. Batch-score a CSV of days -> batch_scored_example.csv
python rainfall_tool.py batch --csv days.csv

# 4. The front-end - opens in your browser
streamlit run app_streamlit.py
```

## Real results (weatherAUS, seed 42, FN:FP = 5:1)

Deployed model: **XGBoost** (best by 5-fold CV PR-AUC = 0.708). Calibration: **none added** - on
training out-of-fold data isotonic lowered ECE slightly (0.0018 vs 0.0039) but the 95% interval of
that improvement included zero, and sigmoid made it clearly worse (0.0322), so the plain model is
kept under the parsimony rule. Cost-optimal threshold at FN:FP = 5:1 (chosen on training
out-of-fold predictions) -> **t = 0.160**; on the held-out test set recall (rain) = 0.841 and
false-alarm rate = 0.289. Top global SHAP drivers: Humidity3pm, Pressure3pm, WindGustSpeed,
Pressure9am, Rainfall - meteorologically sane. Full detail in `MODEL_CARD.md`.

The tool is a decision aid, not an official forecast or warning.

## Fix log

- **2026-09-05** - same pandas 3.x `StringDtype` issue as `rainfall_reference.py`:
  `load_data()`'s check `df[c].dtype == object` silently failed to convert `"Yes"/"No"` to `1/0` on
  real data (pandas 3.0.x stores text columns as `StringDtype`, not legacy `object`), which would
  have crashed training with `ValueError: invalid literal for int() with base 10: 'No'`. Fixed by
  also checking `pd.api.types.is_string_dtype(df[c])`. Verified end-to-end on the real
  weatherAUS file: `train`, `predict --example`, `batch`, and `streamlit run` all confirmed working.
- **2026-12-13** - calibration is now chosen by a parsimony rule on training out-of-fold ECE with
  "no calibration" as a candidate; the threshold is chosen on training out-of-fold predictions.
