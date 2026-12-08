#!/usr/bin/env python3
"""Score the chosen model on test (April to June 2026), once.

Loads the model registered as dublinbikes-empty-t30@candidate and its threshold (fixed
on validate), scores the test split and the two baselines, and bootstraps 95% intervals
by resampling whole days. results/test_scores.json is the marker that the test split has
been used: if it exists the script does nothing, unless --force is given. If the model's
test average precision beats the lookup baseline with an interval that excludes zero,
the model version also gets the alias "champion".

Writes results/test_scores.json.

    ./src/10-evaluate.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
import mlflow.lightgbm
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs
import model_lib as ml

NAME = "10-evaluate"
TEST_SCORES = ml.RESULTS / "test_scores.json"
BOOTSTRAP = 200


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="score test again even if it has been scored")
    args = parser.parse_args()
    log = logs.setup(NAME)
    cfg = ml.load_config()
    try:
        train = ml.load_split("train")
        evaluate_test(log, cfg, train, args.force)
    except Exception as exc:
        logs.log_failure(NAME, error_class=type(exc).__name__, message=str(exc))
        log.exception("failed: %s: %s", type(exc).__name__, exc)
        sys.exit(1)
    log.info("done")


if __name__ == "__main__":
    main()
