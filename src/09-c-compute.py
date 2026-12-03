#!/usr/bin/env python3
"""Measure LightGBM training time on this machine, as evidence for the compute choice.

Uses the best settings from 09-b-train.py (results/lgbm_best_params.json) with a fixed
number of boosting rounds and no early stopping, so every run does the same work:
  1. threads: 1, 2, 4 and 8 CPU threads on the 1M-row tuning sample
  2. rows:    250k, 1M, 4M and all 9.3M train rows on 8 threads
Peak memory of the process is recorded after each run. Run it on an otherwise idle
machine; other work distorts the timings.

Writes results/compute_timing.csv and images/m3/compute_timing.png, and logs each
run to the MLflow experiment dublinbikes-compute.

    ./src/09-c-compute.py
"""

import json
import resource
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs
import model_lib as ml

NAME = "09-c-compute"


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


def main():
    log = logs.setup(NAME)
    cfg = ml.load_config()
    tags = ml.run_tags(cfg)
    best = json.loads((ml.RESULTS / "lgbm_best_params.json").read_text())
    params = {k: v for k, v in best.items() if k != "rounds"}
    rounds = cfg["compute"]["rounds"]
    train = ml.load_split("train")
    target = cfg["target"]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["compute_experiment"])

    plan = [("threads", t, cfg["tuning_sample_rows"]) for t in cfg["compute"]["threads"]]
    plan += [("rows", max(cfg["compute"]["threads"]), n) for n in cfg["compute"]["sample_rows"]]
    rows = []
    for i, (experiment, threads, n) in enumerate(plan, 1):
        data = ml.sample(train, n, cfg["seed"])
        lgb_params = {"objective": "binary", "verbosity": -1, "seed": cfg["seed"], "bagging_freq": 1,
                      "num_threads": threads, **params}
        dtrain = lgb.Dataset(data[ml.FEATURES], data[target].astype(int))
        t = time.time()
        lgb.train(lgb_params, dtrain, num_boost_round=rounds)
        fit_s = time.time() - t
        row = {"experiment": experiment, "threads": threads, "rows": len(data), "rounds": rounds,
               "fit_seconds": round(fit_s, 2), "peak_memory_gb": round(peak_rss_gb(), 2)}
        rows.append(row)
        with mlflow.start_run(run_name=f"{experiment}_{threads}t_{len(data)}rows"):
            mlflow.set_tags(tags)
            mlflow.log_params({k: row[k] for k in ("experiment", "threads", "rows", "rounds")})
            mlflow.log_metrics({"fit_seconds": fit_s, "peak_memory_gb": row["peak_memory_gb"]})
        log.info("%s/%s %-7s threads %d rows %s: %.1fs, peak memory %.2f GB", i, len(plan), experiment, threads,
                 f"{len(data):,}", fit_s, row["peak_memory_gb"])

    df = pd.DataFrame(rows)
    df.to_csv(ml.RESULTS / "compute_timing.csv", index=False)
    th, rw = df[df.experiment == "threads"], df[df.experiment == "rows"]
    base = th.loc[th.threads == 1, "fit_seconds"].iloc[0]
    for _, r in th.iterrows():
        log.info("speed-up with %d threads: %.2fx", r.threads, base / r.fit_seconds)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(th["threads"], base / th["fit_seconds"], "o-", color="#2a6f97", label="measured")
    a.plot(th["threads"], th["threads"], "--", color="grey", label="ideal")
    a.set_xlabel("CPU threads")
    a.set_ylabel("Speed-up over 1 thread")
    a.set_title(f"1M rows, {rounds} rounds")
    a.legend()
    b.plot(rw["rows"] / 1e6, rw["fit_seconds"], "o-", color="#e07a5f")
    b.set_xlabel("Training rows (millions)")
    b.set_ylabel("Fit time (seconds)")
    b.set_title(f"8 threads, {rounds} rounds")
    fig.suptitle("LightGBM training time on Apple M2 CPU (8 cores, 16 GB)")
    fig.tight_layout()
    fig.savefig(ml.IMAGES / "compute_timing.png", dpi=130)
    plt.close(fig)
    log.info("wrote results/compute_timing.csv and images/m3/compute_timing.png")


if __name__ == "__main__":
    main()
