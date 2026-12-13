# Split robustness (supervisor feedback)

Data: real weatherAUS; 142,193 rows; dates 2007-11-01 to 2017-06-25; 49 locations.

## A. Time-ordered split

Train 2007-11-01 to 2015-06-12 (n=106,653); test 2015-06-14 to 2017-06-25 (n=35,493); no-skill PR-AUC on test = 0.2226.

                                   split        model PR_AUC_time_split PR_AUC_random_split    PR_AUC_95CI ROC_AUC Brier ECE_uncalibrated
time-ordered (train earlier, test later)      XGBoost             0.690               0.713 [0.680, 0.700]   0.859 0.112           0.0069
time-ordered (train earlier, test later) RandomForest             0.675               0.702 [0.665, 0.686]   0.851 0.115           0.0124
time-ordered (train earlier, test later)       LogReg             0.646               0.667 [0.635, 0.657]   0.841 0.154           0.1661
time-ordered (train earlier, test later) DecisionTree             0.630               0.649 [0.619, 0.641]   0.830 0.160           0.1738

                         comparison difference           ci95  ci_excludes_zero
      XGBoost minus LogReg (PR-AUC)      0.045 [0.039, 0.050]              True
XGBoost minus DecisionTree (PR-AUC)      0.061 [0.055, 0.065]              True
XGBoost minus RandomForest (PR-AUC)      0.015 [0.012, 0.019]              True

## B. Location-held-out 5-fold CV

                                            split        model PR_AUC_location_CV_mean PR_AUC_location_CV_sd                          per_fold
location-held-out 5-fold (GroupKFold by Location)      XGBoost                   0.695                 0.013 0.684, 0.698, 0.698, 0.717, 0.680
location-held-out 5-fold (GroupKFold by Location) RandomForest                   0.683                 0.010 0.680, 0.683, 0.690, 0.697, 0.667
location-held-out 5-fold (GroupKFold by Location)       LogReg                   0.655                 0.020 0.649, 0.639, 0.652, 0.694, 0.642
location-held-out 5-fold (GroupKFold by Location) DecisionTree                   0.627                 0.020 0.627, 0.619, 0.614, 0.666, 0.612
