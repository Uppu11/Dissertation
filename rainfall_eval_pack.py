import os, sys, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_curve, recall_score, precision_score,
                             confusion_matrix)

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rainfall_reference as rr          # her own pipeline definitions

SEED = rr.SEED
OUT = os.environ.get("OUT_DIR") or HERE
RES = os.path.join(OUT, "results"); FIG = os.path.join(OUT, "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", "1000"))
DEFAULT_RATIO = 5          # FN:FP = 5:1 (flood pre-warning), documented assumption
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def f3(x):
    return f"{x:.3f}"


def ci_str(lo, hi, nd=3):
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def select_calibration(y, oof, ece_fn, n_boot=200, seed=42):
    """Parsimony rule on TRAINING out-of-fold predictions.
    Start from the uncalibrated model; switch to a calibration method only if it lowers ECE and the
    paired-bootstrap 95% CI of the ECE improvement excludes zero. If several qualify, take the lowest ECE."""
    y = np.asarray(y); n = len(y); rng = np.random.default_rng(seed)
    methods = [m for m in oof if m != "uncalibrated"]
    diffs = {m: [] for m in methods}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        e0 = ece_fn(y[i], oof["uncalibrated"][i])
        for m in methods:
            diffs[m].append(e0 - ece_fn(y[i], oof[m][i]))
    e_base = float(ece_fn(y, oof["uncalibrated"]))
    info = {"uncalibrated_oof_ece": round(e_base, 5)}
    qualified = []
    for m in methods:
        lo, hi = np.percentile(diffs[m], [2.5, 97.5])
        e_m = float(ece_fn(y, oof[m]))
        ok = bool(lo > 0)
        info[m] = {"oof_ece": round(e_m, 5), "improvement_vs_uncalibrated": round(e_base - e_m, 5),
                   "improvement_ci95": [round(float(lo), 5), round(float(hi), 5)], "qualifies": ok}
        if ok:
            qualified.append((e_m, m))
    chosen = min(qualified)[1] if qualified else "uncalibrated"
    info["chosen"] = chosen
    return chosen, info


def main():
    df = rr.load_data()
    X, y = df[rr.FEATURES], df["RainTomorrow"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    yt = yte.values
    ytr_v = ytr.values
    info = {"rows_used": int(len(df)), "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "positive_rate_all": float(y.mean()), "positive_rate_train": float(ytr.mean()),
            "positive_rate_test": float(yte.mean()), "xgboost": rr.HAS_XGB,
            "n_boot": N_BOOT, "seed": SEED}
    try:
        import sklearn, xgboost
        info["sklearn"] = sklearn.__version__; info["xgboost_version"] = xgboost.__version__
    except Exception:
        pass
    log("data", info)

    models = rr.make_models()
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---------- A. fit on train, predict test ----------
    fitted, ptest = {}, {}
    for name, m in models.items():
        fitted[name] = m.fit(Xtr, ytr)
        ptest[name] = m.predict_proba(Xte)[:, 1]
        log("fitted", name)

    # ---------- B. 5-fold CV on the TRAIN split, all metrics ----------
    cv = {}
    for name, m in models.items():
        acc = {k: [] for k in ["ap", "roc", "brier", "rec", "rec0"]}
        for tr, te in skf.split(Xtr, ytr):
            mm = clone(m).fit(Xtr.iloc[tr], ytr.iloc[tr])
            p = mm.predict_proba(Xtr.iloc[te])[:, 1]; yy = ytr.iloc[te].values; yh = (p >= .5).astype(int)
            acc["ap"].append(average_precision_score(yy, p)); acc["roc"].append(roc_auc_score(yy, p))
            acc["brier"].append(brier_score_loss(yy, p))
            acc["rec"].append(recall_score(yy, yh)); acc["rec0"].append(recall_score(yy, yh, pos_label=0))
        cv[name] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}
        log("cv done", name, {k: round(v[0], 4) for k, v in cv[name].items()})

    # ---------- C. bootstrap on the held-out test set (paired across models) ----------
    rng = np.random.default_rng(SEED)
    n = len(yt)
    idxs = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    boot = {name: {"ap": [], "roc": [], "brier": [], "rec": []} for name in models}
    for b, idx in enumerate(idxs):
        yb = yt[idx]
        for name in models:
            pb = ptest[name][idx]
            boot[name]["ap"].append(average_precision_score(yb, pb))
            boot[name]["roc"].append(roc_auc_score(yb, pb))
            boot[name]["brier"].append(brier_score_loss(yb, pb))
            boot[name]["rec"].append(recall_score(yb, (pb >= .5).astype(int)))
        if (b + 1) % 250 == 0: log("bootstrap", b + 1, "/", N_BOOT)
    pct = lambda a: np.percentile(a, [2.5, 97.5])

    rows = []
    for name in models:
        p = ptest[name]; yh = (p >= .5).astype(int)
        r = {"model": name,
             "PR_AUC_test": f3(average_precision_score(yt, p)),
             "PR_AUC_test_ci95": ci_str(*pct(boot[name]["ap"])),
             "PR_AUC_cv_mean": f3(cv[name]["ap"][0]), "PR_AUC_cv_sd": f3(cv[name]["ap"][1]),
             "ROC_AUC_test": f3(roc_auc_score(yt, p)), "ROC_AUC_test_ci95": ci_str(*pct(boot[name]["roc"])),
             "ROC_AUC_cv_mean_sd": f"{cv[name]['roc'][0]:.3f} ± {cv[name]['roc'][1]:.3f}",
             "Brier_test": f3(brier_score_loss(yt, p)), "Brier_test_ci95": ci_str(*pct(boot[name]["brier"])),
             "Brier_cv_mean_sd": f"{cv[name]['brier'][0]:.3f} ± {cv[name]['brier'][1]:.3f}",
             "recall_rain@0.5_test": f3(recall_score(yt, yh)),
             "recall_rain@0.5_ci95": ci_str(*pct(boot[name]["rec"])),
             "recall_rain@0.5_cv_mean_sd": f"{cv[name]['rec'][0]:.3f} ± {cv[name]['rec'][1]:.3f}",
             "precision_rain@0.5_test": f3(precision_score(yt, yh, zero_division=0)),
             "recall_norain@0.5_test": f3(recall_score(yt, yh, pos_label=0)),
             "_sort": cv[name]["ap"][0]}
        rows.append(r)
    base = pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")
    base.to_csv(os.path.join(RES, "baseline_metrics_ci.csv"), index=False)
    best = base.iloc[0]["model"]
    log("best by CV PR-AUC:", best)

    # paired PR-AUC differences vs the best model
    drows = []
    for other in [m for m in models if m != best]:
        d = np.array(boot[best]["ap"]) - np.array(boot[other]["ap"])
        lo, hi = pct(d)
        drows.append({"comparison": f"{best} minus {other} (PR-AUC)",
                      "difference": f3(average_precision_score(yt, ptest[best]) - average_precision_score(yt, ptest[other])),
                      "ci95": ci_str(lo, hi), "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    pd.DataFrame(drows).to_csv(os.path.join(RES, "paired_pr_auc_differences.csv"), index=False)

    # ---------- D. calibration (before/after) with CIs ----------
    cal_probs = {"uncalibrated": ptest[best]}
    oof = {}                       # out-of-fold probabilities on the TRAIN split, one entry per candidate
    # candidate 0: NO calibration (the plain model), so that calibration must earn its place
    oof["uncalibrated"] = cross_val_predict(clone(fitted[best]), Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
    log("train out-of-fold predictions uncalibrated")
    for method in ["sigmoid", "isotonic"]:
        cc = CalibratedClassifierCV(fitted[best], method=method, cv=5).fit(Xtr, ytr)
        cal_probs[method] = cc.predict_proba(Xte)[:, 1]
        log("calibrated", method)
        oof[method] = cross_val_predict(CalibratedClassifierCV(clone(fitted[best]), method=method, cv=5),
                                        Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
        log("train out-of-fold predictions", method)

    # choose among {uncalibrated, sigmoid, isotonic} on TRAIN out-of-fold ECE (not on the test set).
    # Parsimony rule: keep the plain model unless a calibration method lowers ECE by an amount whose
    # paired-bootstrap 95% interval excludes zero.
    chosen, sel_info = select_calibration(ytr_v, oof, rr.ece, seed=SEED)
    oof_ece = {m: float(rr.ece(ytr_v, oof[m])) for m in oof}
    pcal = cal_probs[chosen]       # test-set probabilities, used only to REPORT results
    p_sel = oof[chosen]            # train out-of-fold probabilities, used to SELECT the threshold
    log("calibration carried forward (chosen on train OOF ECE, parsimony rule):", chosen, {k: round(v, 4) for k, v in oof_ece.items()})
    log("calibration selection detail:", sel_info)

    cal_boot = {k: {"brier": [], "ece": []} for k in cal_probs}
    for idx in idxs:
        yb = yt[idx]
        for k, pp in cal_probs.items():
            pb = pp[idx]
            cal_boot[k]["brier"].append(brier_score_loss(yb, pb)); cal_boot[k]["ece"].append(rr.ece(yb, pb))
    crow = []
    for k, pp in cal_probs.items():
        crow.append({"model": best, "calibration": k,
                     "Brier": f"{brier_score_loss(yt, pp):.4f}", "Brier_ci95": ci_str(*pct(cal_boot[k]["brier"]), 4),
                     "ECE": f"{rr.ece(yt, pp):.4f}", "ECE_ci95": ci_str(*pct(cal_boot[k]["ece"]), 4),
                     "PR_AUC": f3(average_precision_score(yt, pp))})
    pd.DataFrame(crow).to_csv(os.path.join(RES, "calibration_summary_ci.csv"), index=False)
    # is the isotonic-vs-uncalibrated ECE gain distinguishable from noise?
    de = np.array(cal_boot["uncalibrated"]["ece"]) - np.array(cal_boot["isotonic"]["ece"])
    db = np.array(cal_boot["uncalibrated"]["brier"]) - np.array(cal_boot["isotonic"]["brier"])
    cal_diff = {"ECE_uncal_minus_isotonic": float(rr.ece(yt, cal_probs["uncalibrated"]) - rr.ece(yt, cal_probs["isotonic"])),
                "ECE_diff_ci95": [float(x) for x in pct(de)],
                "Brier_uncal_minus_isotonic": float(brier_score_loss(yt, cal_probs["uncalibrated"]) - brier_score_loss(yt, cal_probs["isotonic"])),
                "Brier_diff_ci95": [float(x) for x in pct(db)]}

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for label in ["uncalibrated", "sigmoid", "isotonic"]:
        frac, mp = calibration_curve(yt, cal_probs[label], n_bins=10, strategy="quantile")
        plt.plot(mp, frac, marker="o", label=f"{label} (ECE={rr.ece(yt, cal_probs[label]):.4f})")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed frequency of rain")
    plt.title(f"Reliability diagram: {best} (before/after calibration)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "reliability_calibration.png"), dpi=150); plt.close()

    # ---------- E. cost sweep, operating point, confusion matrices ----------
    def counts(p, t):
        yh = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yh).ravel()
        return int(tn), int(fp), int(fn), int(tp)

    def pick_threshold(ratio):
        """Cost-optimal threshold chosen on TRAIN out-of-fold predictions only."""
        return float(rr.expected_cost_threshold(ytr_v, p_sel, c_fn=ratio, c_fp=1.0))

    srows = []
    for ratio in [1, 2, 3, 5, 10]:
        t = pick_threshold(ratio)
        t_oracle = float(rr.expected_cost_threshold(yt, pcal, c_fn=ratio, c_fp=1.0))   # comparison only
        tn, fp, fn, tp = counts(pcal, t)
        tn5, fp5, fn5, tp5 = counts(pcal, 0.5)
        cost_t = ratio * fn + fp; cost_05 = ratio * fn5 + fp5
        srows.append({"FN:FP": f"{ratio}:1", "threshold": round(t, 3),
                      "recall_rain": round(tp / (tp + fn), 3), "precision_rain": round(tp / (tp + fp), 3),
                      "false_alarm_rate": round(fp / (fp + tn), 3), "missed_rain_rate": round(fn / (fn + tp), 3),
                      "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                      "expected_cost_per_1000_days": round(cost_t / len(yt) * 1000, 1),
                      "cost_per_1000_days_at_t0.5": round(cost_05 / len(yt) * 1000, 1),
                      "cost_reduction_vs_t0.5_pct": round(100 * (cost_05 - cost_t) / cost_05, 1),
                      "threshold_if_picked_on_test": round(t_oracle, 3)})
    sweep = pd.DataFrame(srows); sweep.to_csv(os.path.join(RES, "cost_sensitivity_sweep.csv"), index=False)
    t_star = pick_threshold(DEFAULT_RATIO)
    tn, fp, fn, tp = counts(pcal, t_star); tn5, fp5, fn5, tp5 = counts(pcal, 0.5)

    # bootstrap CIs at the chosen operating point (threshold held fixed)
    ob = {"recall": [], "far": [], "precision": [], "cost_red": []}
    for idx in idxs:
        yb = yt[idx]; pb = pcal[idx]
        yh = (pb >= t_star).astype(int); yh5 = (pb >= .5).astype(int)
        TP = int(((yh == 1) & (yb == 1)).sum()); FP = int(((yh == 1) & (yb == 0)).sum())
        FN = int(((yh == 0) & (yb == 1)).sum()); TN = int(((yh == 0) & (yb == 0)).sum())
        FN5 = int(((yh5 == 0) & (yb == 1)).sum()); FP5 = int(((yh5 == 1) & (yb == 0)).sum())
        ob["recall"].append(TP / (TP + FN)); ob["far"].append(FP / (FP + TN)); ob["precision"].append(TP / (TP + FP))
        ob["cost_red"].append(100 * ((DEFAULT_RATIO * FN5 + FP5) - (DEFAULT_RATIO * FN + FP)) / (DEFAULT_RATIO * FN5 + FP5))
    op = {"FN:FP": f"{DEFAULT_RATIO}:1", "threshold": round(float(t_star), 3),
          "recall_rain": round(tp / (tp + fn), 3), "recall_ci95": ci_str(*pct(ob["recall"])),
          "false_alarm_rate": round(fp / (fp + tn), 3), "false_alarm_ci95": ci_str(*pct(ob["far"])),
          "precision_rain": round(tp / (tp + fp), 3), "precision_ci95": ci_str(*pct(ob["precision"])),
          "cost_reduction_vs_t0.5_pct": round(100 * ((DEFAULT_RATIO * fn5 + fp5) - (DEFAULT_RATIO * fn + fp)) / (DEFAULT_RATIO * fn5 + fp5), 1),
          "cost_reduction_ci95": ci_str(*pct(ob["cost_red"]), 1)}
    pd.DataFrame([op]).to_csv(os.path.join(RES, "operating_point_ci.csv"), index=False)
    pd.DataFrame([{"threshold": "0.50", "TN": tn5, "FP": fp5, "FN": fn5, "TP": tp5},
                  {"threshold": f"{t_star:.3f} (cost-optimal {DEFAULT_RATIO}:1)", "TN": tn, "FP": fp, "FN": fn, "TP": tp}]
                 ).to_csv(os.path.join(RES, "confusion_matrices.csv"), index=False)

    # PR curve with operating point(s)
    prec, rec, _ = precision_recall_curve(yt, pcal)
    plt.figure(figsize=(6.2, 5))
    plt.plot(rec, prec, lw=2, label=f"{best} ({'no calibration' if chosen == 'uncalibrated' else 'calibrated: ' + chosen})")
    plt.axhline(yt.mean(), ls="--", color="grey", lw=1, label=f"no-skill ({yt.mean():.2f})")
    plt.scatter([tp5 / (tp5 + fn5)], [tp5 / (tp5 + fp5)], color="tab:orange", zorder=5, label="default threshold 0.50")
    plt.scatter([tp / (tp + fn)], [tp / (tp + fp)], color="red", zorder=6,
                label=f"cost-optimal (FN:FP={DEFAULT_RATIO}:1, t={t_star:.3f}, chosen on train)")
    plt.xlabel("Recall (rain)"); plt.ylabel("Precision (rain)")
    plt.title("PR curve with chosen operating point"); plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "pr_curve_operating_point.png"), dpi=150); plt.close()

    # confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, (t, ttl, c) in zip(axes, [(0.5, "Threshold 0.50", (tn5, fp5, fn5, tp5)),
                                      (t_star, f"Cost-optimal t={t_star:.3f} (FN:FP={DEFAULT_RATIO}:1)", (tn, fp, fn, tp))]):
        cm = np.array([[c[0], c[1]], [c[2], c[3]]])
        ax.imshow(cm, cmap="Blues"); ax.set_title(ttl, fontsize=10)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["no rain", "rain"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["no rain", "rain"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "confusion_0.5_vs_costopt.png"), dpi=150); plt.close()

    # ---------- F. summary ----------
    def md(d):
        try: return d.to_markdown(index=False)
        except Exception: return d.to_string(index=False)
    info.update({"best_model": best, "calibration_carried_forward": chosen, "t_star": round(float(t_star), 4),
                 "threshold_selection": "5-fold out-of-fold predictions on the TRAINING split only; "
                                        "test set used once to report",
                 "oof_ece_on_train": {k: round(v, 5) for k, v in oof_ece.items()},
                 "calibration_selection": sel_info,
                 "calibration_difference_uncal_minus_isotonic": cal_diff})
    json.dump(info, open(os.path.join(RES, "run_info.json"), "w"), indent=2)
    with open(os.path.join(RES, "results_pack_summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# Results evidence pack (Upasana pipeline, real weatherAUS)\n\n```\n{json.dumps(info, indent=2)}\n```\n\n")
        f.write("## Baseline (held-out test, 95% bootstrap CIs; 5-fold CV mean ± sd on the training split)\n\n" + md(base) + "\n\n")
        f.write("## Paired PR-AUC differences\n\n" + md(pd.DataFrame(drows)) + "\n\n")
        f.write("## Calibration before/after (with CIs)\n\n" + md(pd.DataFrame(crow)) + "\n\n")
        f.write("## Cost-ratio sensitivity (thresholds chosen on train out-of-fold predictions)\n\n" + md(sweep) + "\n\n")
        f.write("## Chosen operating point\n\n" + md(pd.DataFrame([op])) + "\n")

    # ---------- G. SHAP (global ranking + per-prediction examples) into the same folder ----------
    rr.explain(fitted[best], Xtr, Xte, best)
    log("DONE")


if __name__ == "__main__":
    main()