"""Shared code for model training and evaluation: data loading, features, metrics, run tags.

Imported by 09-b-train.py, 09-c-compute.py and the evaluation scripts, so every
script builds the same features and scores models the same way.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets" / "processed"
MANIFEST = ROOT / "datasets" / "processed.manifest.json"
CONFIG = ROOT / "config" / "train.yaml"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images" / "m3"

LAGS = [5, 10, 15, 30, 60, 180, 360, 720, 1440]
NUMERIC = (
    ["num_bikes_available", "num_docks_available", "capacity", "lat", "lon", "metres_from_centre"]
    + [f"bikes_t_minus_{m}" for m in LAGS]
    + ["bikes_mean_60min", "bikes_std_60min", "bikes_mean_360min", "bikes_std_360min"]
    + ["hour", "day_of_week", "is_weekend", "month", "is_public_holiday"]
    + ["occupancy", "change_30min"]
)
CATEGORICAL = ["station_id"]
FEATURES = NUMERIC + CATEGORICAL


def load_config():
    return yaml.safe_load(CONFIG.read_text())


def data_version():
    """First 12 characters of the SHA256 of the shard manifest written by 09-a-fetch.py."""
    import hashlib
    return hashlib.sha256(MANIFEST.read_text().encode()).hexdigest()[:12]


def load_split(split, stations=None):
    """Load one split with the derived features added. station_id is a categorical
    whose categories are fixed by `stations`, so every split encodes them the same way."""
    df = pd.read_parquet(DATA / f"split={split}")
    df["occupancy"] = df["num_bikes_available"] / df["capacity"]
    df["change_30min"] = df["num_bikes_available"] - df["bikes_t_minus_30"]
    for col in ("is_weekend", "is_public_holiday"):
        df[col] = df[col].astype("int8")
    if stations is None:
        stations = sorted(df["station_id"].unique(), key=int)
    df["station_id"] = pd.Categorical(df["station_id"], categories=stations)
    return df


def sample(df, rows, seed):
    return df if rows >= len(df) else df.sample(n=rows, random_state=seed)


def best_f1_threshold(y, p):
    """Threshold that maximises F1 on (y, p), with the precision and recall there."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[i]), float(f1[i]), float(precision[i]), float(recall[i])


def score(y, p, threshold=None):
    """All metrics for predicted probabilities p. If no threshold is given, the F1-best
    threshold on these labels is used (allowed on validate, never on test)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    out = {
        "average_precision": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
    }
    if threshold is None:
        threshold, f1, prec, rec = best_f1_threshold(y, p)
    else:
        pred = p >= threshold
        tp = float((pred & (y == 1)).sum())
        prec = tp / max(pred.sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    out.update({"threshold": threshold, "f1": f1, "precision": prec, "recall": rec})
    return out


def run_tags(cfg):
    """Lineage and compute tags recorded on every MLflow run."""
    import lightgbm
    import sklearn
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "config"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "unknown", True
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                         text=True).stdout.strip() or platform.processor()
    ram = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    return {
        "git_commit": commit + ("-dirty" if dirty else ""),
        "data_version": data_version(),
        "seed": str(cfg["seed"]),
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "cpu": cpu,
        "cpu_cores": str(os.cpu_count()),
        "ram_gb": str(round(int(ram) / 2**30)) if ram.isdigit() else "unknown",
        "accelerator": "none (CPU only)",
    }


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")
