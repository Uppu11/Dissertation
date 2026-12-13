"""
======================================================================
Robustness check for the headline PR-AUC (supervisor feedback, 12 Dec).

WHY: the main results use a random stratified 75/25 split. weatherAUS is a
daily time series from many weather stations, so neighbouring days (and the
same station) can fall on both sides of a random split. That can make the
headline PR-AUC optimistic. This script re-estimates PR-AUC under two
stricter designs, using exactly the same 10 features, the same four models
and the same fixed hyperparameters as the main pipeline (rainfall_reference):

  A. TIME-ORDERED SPLIT  - train on the earliest ~75% of dates, test on the
     latest ~25%. A 1-day gap separates them. Closest to real use
     (predict the future from the past).
  B. LOCATION-HELD-OUT 5-FOLD (GroupKFold by Location) - each fold tests on
     weather stations the model has never seen. Tests spatial generalisation.

Date and Location are used ONLY to build the splits. They are NOT features.

Run (PowerShell, venv active, from the project folder):
    $env:WEATHERAUS_CSV = "data\\weatherAUS.csv"
    $env:OUT_DIR = "out_eval"
    python rainfall_split_robustness.py

Optional environment variables:  N_BOOT (default 1000), SKIP_GROUP=1 (skip B).
Outputs (in out_eval/results): robustness_time_split.csv,
robustness_location_cv.csv, robustness_summary.md, robustness_info.json
======================================================================
"""
import os
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rainfall_reference as rr          # same features / models as the main pipeline

SEED = rr.SEED
OUT = os.environ.get("OUT_DIR") or HERE
RES = os.path.join(OUT, "results")
os.makedirs(RES, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", "1000"))
TRAIN_FRAC = 0.75
GAP_DAYS = 1
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def f3(x):
    return f"{x:.3f}"


def load_with_dates():
    """Same cleaning as rr.load_data (10 features, rows with missing target removed),
    but ALSO keep Date and Location so the splits can be built."""
    path = os.environ.get("WEATHERAUS_CSV")
    if path and os.path.exists(path):
        raw = pd.read_csv(path)
        for c in ["Date", "Location"]:
            if c not in raw.columns:
                raise SystemExit(f"Column {c} not found in {path}; cannot build the split.")
        df = raw[["Date", "Location"] + [c for c in rr.FEATURES if c in raw.columns] + ["RainTomorrow"]].copy()
        for c in ["RainToday", "RainTomorrow"]:
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
                df[c] = df[c].map({"Yes": 1, "No": 0})
        df = df.dropna(subset=["RainTomorrow"])
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).reset_index(drop=True)
        return df, "real weatherAUS"
    # No CSV: synthetic proxy with made-up Date/Location, ONLY so the script can be tested.
    df = rr.load_data().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    start = pd.Timestamp("2008-01-01")
    df["Date"] = start + pd.to_timedelta(rng.integers(0, 3300, len(df)), unit="D")
    df["Location"] = rng.integers(0, 40, len(df)).astype(str)
    return df, "synthetic proxy (test run only)"


def boot_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(average_precision_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5]), np.array(vals)


def main():
    df, source = load_with_dates()
    log("data:", source, df.shape, "dates", df["Date"].min().date(), "to", df["Date"].max().date(),
        "| locations:", df["Location"].nunique())
    X, y = df[rr.FEATURES], df["RainTomorrow"].astype(int).values
    info = {"source": source, "rows_used": int(len(df)), "n_locations": int(df["Location"].nunique()),
            "date_min": str(df["Date"].min().date()), "date_max": str(df["Date"].max().date()),
            "n_boot": N_BOOT, "seed": SEED, "gap_days": GAP_DAYS}

    # ------------------------------------------------------------------
    # A. time-ordered split
    # ------------------------------------------------------------------
    cutoff = df["Date"].quantile(TRAIN_FRAC)
    tr = (df["Date"] <= cutoff).values
    te = (df["Date"] >= cutoff + pd.Timedelta(days=GAP_DAYS + 1)).values
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    info.update({
        "time_split": {
            "train_from": str(df.loc[tr, "Date"].min().date()), "train_to": str(df.loc[tr, "Date"].max().date()),
            "test_from": str(df.loc[te, "Date"].min().date()), "test_to": str(df.loc[te, "Date"].max().date()),
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "positive_rate_train": round(float(ytr.mean()), 4), "positive_rate_test": round(float(yte.mean()), 4),
            "no_skill_pr_auc_test": round(float(yte.mean()), 4)}})
    log("time split:", info["time_split"])

    models = rr.make_models()
    ptest, rows = {}, []
    for name, m in models.items():
        m = clone(m).fit(Xtr, ytr)
        ptest[name] = m.predict_proba(Xte)[:, 1]
        log("fitted (time split)", name)
    boots = {}
    for name, p in ptest.items():
        (lo, hi), boots[name] = boot_ci(yte, p, N_BOOT, SEED)
        rows.append({"model": name,
                     "PR_AUC_time_split": f3(average_precision_score(yte, p)),
                     "PR_AUC_95CI": f"[{lo:.3f}, {hi:.3f}]",
                     "ROC_AUC": f3(roc_auc_score(yte, p)),
                     "Brier": f3(brier_score_loss(yte, p)),
                     "ECE_uncalibrated": f"{rr.ece(yte, p):.4f}",
                     "_s": average_precision_score(yte, p)})
        log("bootstrap done", name)
    tdf = pd.DataFrame(rows).sort_values("_s", ascending=False).drop(columns="_s").reset_index(drop=True)

    # compare with the main random-split result, if the evidence pack output is there
    rand_csv = os.path.join(RES, "baseline_metrics_ci.csv")
    if os.path.exists(rand_csv):
        b = pd.read_csv(rand_csv)
        mp = dict(zip(b["model"], b["PR_AUC_test"].astype(str)))
        tdf.insert(2, "PR_AUC_random_split", tdf["model"].map(mp))
    tdf.insert(0, "split", "time-ordered (train earlier, test later)")
    tdf.to_csv(os.path.join(RES, "robustness_time_split.csv"), index=False)

    best = tdf.iloc[0]["model"]
    drows = []
    for other in [m for m in ptest if m != best]:
        d = boots[best] - boots[other]
        lo, hi = np.percentile(d, [2.5, 97.5])
        drows.append({"comparison": f"{best} minus {other} (PR-AUC)",
                      "difference": f3(average_precision_score(yte, ptest[best]) - average_precision_score(yte, ptest[other])),
                      "ci95": f"[{lo:.3f}, {hi:.3f}]", "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    ddf = pd.DataFrame(drows)
    ddf.to_csv(os.path.join(RES, "robustness_time_split_paired.csv"), index=False)
    info["time_split_best_model"] = best

    # ------------------------------------------------------------------
    # B. location-held-out GroupKFold
    # ------------------------------------------------------------------
    gdf = None
    if os.environ.get("SKIP_GROUP") != "1":
        groups = df["Location"].values
        gkf = GroupKFold(n_splits=5)
        acc = {n: [] for n in models}
        for k, (a, b_) in enumerate(gkf.split(X, y, groups)):
            for name, m in models.items():
                mm = clone(m).fit(X.iloc[a], y[a])
                acc[name].append(average_precision_score(y[b_], mm.predict_proba(X.iloc[b_])[:, 1]))
            log(f"location fold {k + 1}/5 done (test stations: {len(set(groups[b_]))}, "
                f"positive rate {y[b_].mean():.3f})")
        grows = [{"model": n, "PR_AUC_location_CV_mean": f3(np.mean(v)), "PR_AUC_location_CV_sd": f3(np.std(v)),
                  "per_fold": ", ".join(f3(x) for x in v), "_s": np.mean(v)} for n, v in acc.items()]
        gdf = pd.DataFrame(grows).sort_values("_s", ascending=False).drop(columns="_s").reset_index(drop=True)
        gdf.insert(0, "split", "location-held-out 5-fold (GroupKFold by Location)")
        gdf.to_csv(os.path.join(RES, "robustness_location_cv.csv"), index=False)

    with open(os.path.join(RES, "robustness_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    def md(d):
        try:
            return d.to_markdown(index=False)
        except Exception:
            return d.to_string(index=False)

    ts = info["time_split"]
    with open(os.path.join(RES, "robustness_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Split robustness (supervisor feedback)\n\n")
        f.write(f"Data: {source}; {info['rows_used']:,} rows; dates {info['date_min']} to {info['date_max']}; "
                f"{info['n_locations']} locations.\n\n")
        f.write("## A. Time-ordered split\n\n")
        f.write(f"Train {ts['train_from']} to {ts['train_to']} (n={ts['n_train']:,}); "
                f"test {ts['test_from']} to {ts['test_to']} (n={ts['n_test']:,}); "
                f"no-skill PR-AUC on test = {ts['no_skill_pr_auc_test']}.\n\n")
        f.write(md(tdf) + "\n\n" + md(ddf) + "\n\n")
        if gdf is not None:
            f.write("## B. Location-held-out 5-fold CV\n\n" + md(gdf) + "\n")
    log("DONE. Files written to", RES)
    print("\n=== A. TIME-ORDERED SPLIT ===")
    print(f"train {ts['train_from']} to {ts['train_to']} (n={ts['n_train']:,}) | "
          f"test {ts['test_from']} to {ts['test_to']} (n={ts['n_test']:,}) | no-skill {ts['no_skill_pr_auc_test']}")
    print(tdf.to_string(index=False))
    print(ddf.to_string(index=False))
    if gdf is not None:
        print("\n=== B. LOCATION-HELD-OUT 5-FOLD ===")
        print(gdf.to_string(index=False))


if __name__ == "__main__":
    main()
