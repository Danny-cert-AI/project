#!/usr/bin/env python3
"""Score the chosen model on test once, then analyse its errors on validate.

1. Test (April to June 2026), scored once. Loads the model registered as
   dublinbikes-empty-t30@candidate and its threshold (fixed on validate), scores the
   test split and the two baselines, and bootstraps 95% intervals by resampling whole
   days. results/test_scores.json is the marker that the test split has been used:
   if it exists this step is skipped, unless --force is given. If the model's test
   average precision beats the lookup baseline with an interval that excludes zero,
   the model version also gets the alias "champion".
2. Error analysis on validate (January to March 2026), using the validate predictions
   saved by 09-b-train.py: by station, by hour of day, by current bike count, by
   missing lag readings, calibration, and confidently wrong predictions.

Writes results/test_scores.json, results/error_*.csv and images/m3/error_*.png.

    ./src/10-evaluate.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs
import model_lib as ml

NAME = "10-evaluate"
TEST_SCORES = ml.RESULTS / "test_scores.json"
VAL_PRED = ml.ROOT / "models" / "val_pred_lightgbm_full.npy"
BOOTSTRAP = 200
BLUE, ORANGE, GREY = "#2a6f97", "#e07a5f", "#8d99ae"


def lookup_baseline(train, target):
    rate = float(train[target].mean())
    table = train.groupby(train["num_bikes_available"].clip(0, 40))[target].mean()
    return lambda df: df["num_bikes_available"].clip(0, 40).map(table).fillna(rate).to_numpy()


def bootstrap_by_day(days, y, preds, rng, reps):
    """95% intervals for each model's average precision and for each model minus the
    lookup baseline, resampling whole days (readings on the same day are not independent)."""
    uniq = np.unique(days)
    index = {d: np.flatnonzero(days == d) for d in uniq}
    samples = {k: [] for k in preds}
    diffs = {k: [] for k in preds if k != "baseline_lookup"}
    for _ in range(reps):
        rows = np.concatenate([index[d] for d in rng.choice(uniq, size=len(uniq), replace=True)])
        ap = {k: average_precision_score(y[rows], p[rows]) for k, p in preds.items()}
        for k in preds:
            samples[k].append(ap[k])
        for k in diffs:
            diffs[k].append(ap[k] - ap["baseline_lookup"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {k: ci(v) for k, v in samples.items()}, {k: ci(v) for k, v in diffs.items()}


def evaluate_test(log, cfg, train, force):
    if TEST_SCORES.exists() and not force:
        log.info("test already scored (%s exists); skipping. Use --force to score it again.",
                 TEST_SCORES.relative_to(ml.ROOT))
        return json.loads(TEST_SCORES.read_text())
    target, name = cfg["target"], cfg["mlflow"]["registered_model"]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    client = MlflowClient()
    version = client.get_model_version_by_alias(name, "candidate")
    threshold = float(version.tags["threshold"])
    booster = mlflow.lightgbm.load_model(f"models:/{name}@candidate")
    log.info("loaded %s version %s (threshold %.4f)", name, version.version, threshold)

    test = ml.load_split("test", list(train["station_id"].cat.categories))
    y = test[target].astype(int).to_numpy()
    val_scores = json.loads((ml.RESULTS / "validate_scores.json").read_text())
    t = time.time()
    preds = {
        "lightgbm_full": booster.predict(test[ml.FEATURES]),
        "baseline_lookup": lookup_baseline(train, target)(test),
        "baseline_empty_now": (test["num_bikes_available"] == 0).astype(float).to_numpy(),
    }
    log.info("scored %s test rows in %.1fs; %.2f%% empty at t+30", f"{len(test):,}", time.time() - t, 100 * y.mean())
    result = {"rows": len(test), "empty_rate": float(y.mean()), "model_version": version.version, "models": {}}
    for k, p in preds.items():
        thr = threshold if k == "lightgbm_full" else val_scores[k]["threshold"]
        s = ml.score(y, p, threshold=thr)
        result["models"][k] = s
        log.info("test %-20s AP %.4f  ROC-AUC %.4f  log loss %.4f  F1 %.4f  precision %.4f  recall %.4f",
                 k, s["average_precision"], s["roc_auc"], s["log_loss"], s["f1"], s["precision"], s["recall"])
    t = time.time()
    days = test["last_reported"].dt.date.to_numpy()
    ap_ci, diff_ci = bootstrap_by_day(days, y, preds, np.random.default_rng(cfg["seed"]), BOOTSTRAP)
    log.info("bootstrap (%d resamples of %d days) in %.0fs", BOOTSTRAP, len(np.unique(days)), time.time() - t)
    for k in preds:
        result["models"][k]["average_precision_ci95"] = ap_ci[k]
    result["ap_minus_lookup_ci95"] = diff_ci
    for k, (lo, hi) in diff_ci.items():
        log.info("AP %s minus lookup baseline: 95%% interval %.4f to %.4f", k, lo, hi)

    tags = ml.run_tags(cfg)
    with mlflow.start_run(run_name="test_evaluation"):
        mlflow.set_tags({**tags, "model_version": version.version})
        s = result["models"]["lightgbm_full"]
        mlflow.log_metrics({f"test_{k}": v for k, v in s.items() if isinstance(v, (int, float))})
        mlflow.log_metrics({"test_ap_ci_low": ap_ci["lightgbm_full"][0], "test_ap_ci_high": ap_ci["lightgbm_full"][1]})
    client.set_model_version_tag(name, version.version, "test_average_precision", f"{s['average_precision']:.4f}")
    if diff_ci["lightgbm_full"][0] > 0:
        client.set_registered_model_alias(name, "champion", version.version)
        result["champion"] = True
        log.info("lightgbm beats the lookup baseline on test; alias champion set on version %s", version.version)
    else:
        result["champion"] = False
        log.info("lightgbm does not clearly beat the lookup baseline on test; no champion alias")
    ml.write_json(TEST_SCORES, result)
    return result


def group_scores(df, by, threshold):
    def f(g):
        y, p = g["y"].to_numpy(), g["p"].to_numpy()
        pred = p >= threshold
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        return pd.Series({
            "rows": len(g), "empty_rate": y.mean(),
            "average_precision": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "false_positives": fp, "false_negatives": fn,
            "error_rate": (fp + fn) / len(g),
        })
    return df.groupby(by, observed=True).apply(f, include_groups=False).reset_index()


def error_analysis(log, cfg, train):
    target = cfg["target"]
    val = ml.load_split("validate", list(train["station_id"].cat.categories))
    threshold = json.loads((ml.RESULTS / "validate_scores.json").read_text())["lightgbm_full"]["threshold"]
    df = val[["station_id", "last_reported", "num_bikes_available", "hour", "is_weekend", "capacity"]].copy()
    df["y"] = val[target].astype(int).to_numpy()
    df["p"] = np.load(VAL_PRED)
    df["pred"] = df["p"] >= threshold
    lag_cols = [f"bikes_t_minus_{m}" for m in ml.LAGS[:5]]
    df["missing_recent_lag"] = val[lag_cols].isna().any(axis=1)
    df["bikes_now"] = pd.cut(df["num_bikes_available"], [-1, 0, 2, 5, 10, 100],
                             labels=["0", "1-2", "3-5", "6-10", "11+"])
    df["day_type"] = np.where(df["is_weekend"] == 1, "weekend", "weekday")
    df["transition"] = np.select(
        [(df.num_bikes_available == 0) & (df.y == 1), (df.num_bikes_available == 0) & (df.y == 0),
         (df.num_bikes_available > 0) & (df.y == 1)],
        ["stays empty", "refilled", "becomes empty"], "stays non-empty")
    log.info("validate: %s rows, threshold %.4f", f"{len(df):,}", threshold)

    out = {}
    out["transition"] = group_scores(df, "transition", threshold)
    out["bikes_now"] = group_scores(df, "bikes_now", threshold)
    out["hour"] = group_scores(df, ["day_type", "hour"], threshold)
    out["station"] = group_scores(df, "station_id", threshold).sort_values("error_rate", ascending=False)
    out["missing_lag"] = group_scores(df, "missing_recent_lag", threshold)
    for k, v in out.items():
        v.to_csv(ml.RESULTS / f"error_by_{k}.csv", index=False, float_format="%.4f")
    for k in ("transition", "bikes_now", "missing_lag"):
        log.info("by %s:\n%s", k, out[k].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log.info("worst 5 stations by error rate:\n%s",
             out["station"].head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Confidently wrong: very sure and wrong
    fp = df[(df.p >= 0.9) & (df.y == 0)]
    fn = df[(df.p <= 0.1) & (df.y == 1)]
    conf = {
        "confident_false_positives": len(fp), "confident_false_negatives": len(fn),
        "fp_bikes_now_zero_share": float((fp.num_bikes_available == 0).mean()) if len(fp) else None,
        "fn_bikes_now_median": float(fn.num_bikes_available.median()) if len(fn) else None,
        "fn_top_hours": fn["hour"].value_counts().head(3).to_dict(),
        "fn_top_stations": fn["station_id"].astype(str).value_counts().head(5).to_dict(),
        "fp_top_stations": fp["station_id"].astype(str).value_counts().head(5).to_dict(),
    }
    ml.write_json(ml.RESULTS / "error_confident.json", conf)
    log.info("confidently wrong: %s", conf)

    # Calibration in 10 probability bands
    bands = pd.cut(df["p"], np.linspace(0, 1, 11), include_lowest=True)
    calib = df.groupby(bands, observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"),
                                                 rows=("y", "size")).reset_index(drop=True)
    calib.to_csv(ml.RESULTS / "error_calibration.csv", index=False, float_format="%.4f")
    log.info("calibration:\n%s", calib.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    plots(df, out, calib)


def plots(df, out, calib):
    ml.IMAGES.mkdir(parents=True, exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for day, color in (("weekday", BLUE), ("weekend", ORANGE)):
        h = out["hour"][out["hour"]["day_type"] == day]
        a.plot(h["hour"], h["recall"], "o-", color=color, ms=3, label=f"{day} recall")
        a.plot(h["hour"], h["precision"], "s--", color=color, ms=3, label=f"{day} precision")
    a.set_xlabel("Hour of day (Irish time)")
    a.set_ylabel("Precision / recall at threshold")
    a.set_title("By hour of day")
    a.set_ylim(0, 1)
    a.legend(fontsize=7)
    t = out["transition"].set_index("transition").loc[["stays empty", "becomes empty", "refilled", "stays non-empty"]]
    wrong = t["false_negatives"] + t["false_positives"]
    b.bar(t.index, wrong, color=[BLUE, ORANGE, GREY, GREY])
    for i, (w, r) in enumerate(zip(wrong, t["rows"])):
        b.text(i, w, f"{int(w):,}\nof {int(r):,}", ha="center", va="bottom", fontsize=8)
    b.set_ylabel("Wrong predictions")
    b.set_title("By what happens in the next 30 minutes")
    b.set_ylim(0, wrong.max() * 1.25)
    fig.suptitle("LightGBM errors on validate (Jan to Mar 2026)")
    fig.tight_layout()
    fig.savefig(ml.IMAGES / "error_hour_transition.png", dpi=130)
    plt.close(fig)

    s = out["station"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.scatter(s["empty_rate"], s["recall"], s=12, color=BLUE)
    for _, r in s.head(5).iterrows():
        a.annotate(str(r["station_id"]), (r["empty_rate"], r["recall"]), fontsize=7, xytext=(3, 3),
                   textcoords="offset points")
    a.set_xlabel("Share of readings empty at t+30")
    a.set_ylabel("Recall at threshold")
    a.set_title("By station (5 highest error rates labelled)")
    b.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    b.plot(calib["predicted"], calib["observed"], "o-", color=ORANGE)
    b.set_xlabel("Mean predicted probability")
    b.set_ylabel("Observed share empty")
    b.set_title("Calibration (10 bands)")
    fig.tight_layout()
    fig.savefig(ml.IMAGES / "error_station_calibration.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="score test again even if it has been scored")
    args = parser.parse_args()
    log = logs.setup(NAME)
    cfg = ml.load_config()
    try:
        train = ml.load_split("train")
        evaluate_test(log, cfg, train, args.force)
        error_analysis(log, cfg, train)
    except Exception as exc:
        logs.log_failure(NAME, error_class=type(exc).__name__, message=str(exc))
        log.exception("failed: %s: %s", type(exc).__name__, exc)
        sys.exit(1)
    log.info("done")


if __name__ == "__main__":
    main()
