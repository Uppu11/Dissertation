# Model Card — Calibrated, Cost-Aware Rain Tool

*Generated 2026-12-13T12:30:42+00:00 · data: real weatherAUS · seed 42 · schema week2-v2*

## Intended use
Decision-support: given a day's weather features, output a **calibrated** probability of rain tomorrow and a **cost-based** recommendation (issue a rain warning or not), with a per-prediction explanation. Not a safety-critical forecast; a decision aid.

## What is inside the artifact (`model/rain_tool.joblib`)
- **Deployed model:** XGBoost (chosen by 5-fold CV PR-AUC).
- **Calibration:** none added. On training out-of-fold data no calibration method improved ECE significantly, so the plain model is used (its probabilities were already well calibrated).
- **Decision threshold:** 0.160, derived from an explicit cost assumption of **FN:FP = 5:1** (a missed rain-day is 5x costlier than a false alarm).
- **How the threshold was chosen:** 5-fold out-of-fold predictions on the training split (not on the test set); the test set is used once to report the operating point below.
- **Explainer:** per-prediction SHAP on the deployed model's base estimator.

## Operating point (held-out test)
- recall (rain): 0.841  ·  precision (rain): 0.457
- false-alarm rate: 0.289  ·  missed-rain rate: 0.159

## Global drivers (mean |SHAP|)
Humidity3pm, Pressure3pm, WindGustSpeed, Pressure9am, Rainfall

## Key limitations
- The cost ratio is an **assumption**, not a measured cost — report the sensitivity sweep alongside it.
- Trained on weatherAUS; **regional transfer to Nepal is not validated** and is documented as future work.
- Calibration was already near-perfect on the base model, so any calibration layer is a small gain; on the held-out test set the difference was not statistically significant.

## How to run
```
python3 rainfall_tool.py train
python3 rainfall_tool.py predict --example
python3 rainfall_tool.py batch --csv days.csv
```