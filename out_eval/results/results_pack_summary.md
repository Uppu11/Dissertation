# Results evidence pack (Upasana pipeline, real weatherAUS)

```
{
  "rows_used": 142193,
  "n_train": 106644,
  "n_test": 35549,
  "positive_rate_all": 0.22418121848473554,
  "positive_rate_train": 0.2241851393421102,
  "positive_rate_test": 0.2241694562434949,
  "xgboost": true,
  "n_boot": 1000,
  "seed": 42,
  "sklearn": "1.9.0",
  "xgboost_version": "3.4.1",
  "best_model": "XGBoost",
  "calibration_carried_forward": "uncalibrated",
  "t_star": 0.16,
  "threshold_selection": "5-fold out-of-fold predictions on the TRAINING split only; test set used once to report",
  "oof_ece_on_train": {
    "uncalibrated": 0.00385,
    "sigmoid": 0.03224,
    "isotonic": 0.00179
  },
  "calibration_selection": {
    "uncalibrated_oof_ece": 0.00385,
    "sigmoid": {
      "oof_ece": 0.03224,
      "improvement_vs_uncalibrated": -0.02839,
      "improvement_ci95": [
        -0.02931,
        -0.02669
      ],
      "qualifies": false
    },
    "isotonic": {
      "oof_ece": 0.00179,
      "improvement_vs_uncalibrated": 0.00206,
      "improvement_ci95": [
        -0.00053,
        0.00338
      ],
      "qualifies": false
    },
    "chosen": "uncalibrated"
  },
  "calibration_difference_uncal_minus_isotonic": {
    "ECE_uncal_minus_isotonic": 0.0009726118116554936,
    "ECE_diff_ci95": [
      -0.002012262250209427,
      0.003940424756532016
    ],
    "Brier_uncal_minus_isotonic": 0.00013571896844462306,
    "Brier_diff_ci95": [
      -1.3752577150526181e-05,
      0.00028849435425971524
    ]
  }
}
```

## Baseline (held-out test, 95% bootstrap CIs; 5-fold CV mean ± sd on the training split)

       model PR_AUC_test PR_AUC_test_ci95 PR_AUC_cv_mean PR_AUC_cv_sd ROC_AUC_test ROC_AUC_test_ci95 ROC_AUC_cv_mean_sd Brier_test Brier_test_ci95 Brier_cv_mean_sd recall_rain@0.5_test recall_rain@0.5_ci95 recall_rain@0.5_cv_mean_sd precision_rain@0.5_test recall_norain@0.5_test
     XGBoost       0.713   [0.703, 0.723]          0.708        0.008        0.869    [0.864, 0.873]      0.867 ± 0.004      0.109  [0.107, 0.111]    0.110 ± 0.002                0.500       [0.489, 0.511]              0.497 ± 0.006                   0.746                  0.951
RandomForest       0.702   [0.692, 0.712]          0.697        0.009        0.866    [0.861, 0.870]      0.862 ± 0.004      0.111  [0.109, 0.113]    0.112 ± 0.002                0.471       [0.461, 0.483]              0.471 ± 0.006                   0.749                  0.954
      LogReg       0.667   [0.657, 0.677]          0.658        0.006        0.851    [0.846, 0.856]      0.849 ± 0.003      0.155  [0.153, 0.157]    0.156 ± 0.002                0.761       [0.752, 0.769]              0.753 ± 0.007                   0.505                  0.784
DecisionTree       0.649   [0.639, 0.660]          0.643        0.009        0.840    [0.835, 0.844]      0.837 ± 0.004      0.158  [0.156, 0.160]    0.159 ± 0.002                0.721       [0.711, 0.730]              0.722 ± 0.020                   0.506                  0.796

## Paired PR-AUC differences

                         comparison difference           ci95  ci_excludes_zero
      XGBoost minus LogReg (PR-AUC)      0.046 [0.040, 0.051]              True
XGBoost minus DecisionTree (PR-AUC)      0.063 [0.058, 0.069]              True
XGBoost minus RandomForest (PR-AUC)      0.011 [0.008, 0.014]              True

## Calibration before/after (with CIs)

  model  calibration  Brier       Brier_ci95    ECE         ECE_ci95 PR_AUC
XGBoost uncalibrated 0.1090 [0.1069, 0.1110] 0.0050 [0.0040, 0.0093]  0.713
XGBoost      sigmoid 0.1104 [0.1082, 0.1126] 0.0328 [0.0296, 0.0364]  0.713
XGBoost     isotonic 0.1089 [0.1068, 0.1109] 0.0040 [0.0035, 0.0084]  0.713

## Cost-ratio sensitivity (thresholds chosen on train out-of-fold predictions)

FN:FP  threshold  recall_rain  precision_rain  false_alarm_rate  missed_rain_rate   TP    FP   FN    TN  expected_cost_per_1000_days  cost_per_1000_days_at_t0.5  cost_reduction_vs_t0.5_pct  threshold_if_picked_on_test
  1:1      0.480        0.514           0.730             0.055             0.486 4095  1515 3874 26065                        151.6                       150.3                        -0.8                        0.495
  2:1      0.330        0.653           0.626             0.113             0.347 5205  3106 2764 24474                        242.9                       262.5                         7.5                        0.315
  3:1      0.245        0.741           0.554             0.172             0.259 5905  4755 2064 22825                        307.9                       374.6                        17.8                        0.235
  5:1      0.160        0.841           0.457             0.289             0.159 6702  7957 1267 19623                        402.0                       598.9                        32.9                        0.175
 10:1      0.090        0.929           0.362             0.474             0.071 7406 13065  563 14515                        525.9                      1159.7                        54.7                        0.095

## Chosen operating point

FN:FP  threshold  recall_rain    recall_ci95  false_alarm_rate false_alarm_ci95  precision_rain precision_ci95  cost_reduction_vs_t0.5_pct cost_reduction_ci95
  5:1       0.16        0.841 [0.833, 0.849]             0.289   [0.283, 0.294]           0.457 [0.450, 0.466]                        32.9        [31.1, 34.7]
