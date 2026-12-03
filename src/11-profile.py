#!/usr/bin/env python3
"""Profile the compute and memory use of the Milestone 3 LightGBM model.

Training uses the chosen settings (results/lgbm_best_params.json) with a fixed 300
rounds on all 9.3M training rows, so every measurement does the same work. Inference
uses the registered model itself (dublinbikes-empty-t30@champion, 1,201 trees).

1. Stages: read Parquet, build features, LightGBM binning (Dataset), training (time
   per round), prediction, model save and load. Process memory (RSS) is sampled every
   0.1 s throughout. A separate process (--cprofile) runs binning, training and
   prediction under cProfile (results/profiling/train.prof, view with snakeviz).
2. Inference latency against batch size (1 to 100,000 rows), with pandas and numpy
   input, and with 1 thread against the default.
3. Mitigations: 8 threads, 63 bins instead of 255, 31 leaves instead of 138, the 10
   most important features only, and float32 input. Each reports binning time,
   training time, peak memory and validate average precision.

Writes results/profiling/*.csv and images/profiling/*.png.

    ./src/11-profile.py              # stages, memory, latency and mitigations
    ./src/11-profile.py --cprofile   # cProfile pass, as a separate process
"""

import argparse
import cProfile
import json
import pstats
import sys
import threading
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs
import model_lib as ml

NAME = "11-profile"
OUT = ml.RESULTS / "profiling"
IMG = ml.ROOT / "images" / "profiling"
ROUNDS = 300
THREADS = 4
BATCHES = [1, 10, 100, 1_000, 10_000, 100_000]
BLUE, ORANGE, GREY = "#2a6f97", "#e07a5f", "#8d99ae"


class Memory(threading.Thread):
    """Samples this process's resident memory (RSS) every 0.1 s and records stage marks."""

    def __init__(self):
        super().__init__(daemon=True)
        self.proc, self.samples, self.marks, self.t0 = psutil.Process(), [], [], time.perf_counter()
        self.running = True

    def run(self):
        while self.running:
            self.samples.append((time.perf_counter() - self.t0, self.proc.memory_info().rss / 2**30))
            time.sleep(0.1)

    def mark(self, stage):
        self.marks.append((time.perf_counter() - self.t0, stage))

    def peak_since(self, t):
        vals = [m for s, m in self.samples if s >= t - self.t0]
        return max(vals) if vals else self.proc.memory_info().rss / 2**30

    def now(self):
        return self.proc.memory_info().rss / 2**30


def params(best, **over):
    p = {"objective": "binary", "verbosity": -1, "seed": 42, "bagging_freq": 1, "num_threads": THREADS,
         **{k: v for k, v in best.items() if k != "rounds"}}
    p.update(over)
    return p


def build_features(df, stations):
    df["occupancy"] = df["num_bikes_available"] / df["capacity"]
    df["change_30min"] = df["num_bikes_available"] - df["bikes_t_minus_30"]
    for col in ("is_weekend", "is_public_holiday"):
        df[col] = df[col].astype("int8")
    df["station_id"] = pd.Categorical(df["station_id"], categories=stations)
    return df


def cpu_profile(log, best, val):
    """cProfile of binning, training and prediction, run as its own process (--cprofile).
    It cannot share a run with the memory sampler: on Python 3.14 cProfile also records
    other Python threads, so the sampler's sleeps were counted, and the memory it leaves
    allocated would raise every memory figure that follows."""
    train = build_features(pd.read_parquet(ml.DATA / "split=train"), list(val["station_id"].cat.categories))
    X, y = train[ml.FEATURES], train["empty_t_plus_30"].astype(int)
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    ds = lgb.Dataset(X, y, params={"max_bin": 255, "verbosity": -1})
    booster = lgb.train(params(best), ds, num_boost_round=ROUNDS)
    booster.predict(val[ml.FEATURES])
    prof.disable()
    wall = time.perf_counter() - t
    prof.dump_stats(str(OUT / "train.prof"))
    stats = pstats.Stats(prof)
    with open(OUT / "cprofile_top.txt", "w") as fh:
        stats.stream = fh
        stats.sort_stats("tottime").print_stats(15)
    top = sorted(stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:8]
    total = sum(v[2] for v in stats.stats.values())
    log.info("cProfile: %.1fs wall, %.1fs recorded self time", wall, total)
    for (file, line, fn), v in top:
        log.info("  cProfile self time %6.1fs (%4.1f%%) %s (%s)", v[2], 100 * v[2] / total, fn, Path(file).name)


def stage_profile(log, mem, best, val):
    """Stages 1 to 7 on the full training split, with memory sampled throughout."""
    rows = []

    def record(stage, t, rss_before, extra=None):
        rows.append({"stage": stage, "seconds": round(time.perf_counter() - t, 2),
                     "rss_before_gb": round(rss_before, 2), "rss_after_gb": round(mem.now(), 2),
                     "peak_gb": round(mem.peak_since(t), 2), **(extra or {})})
        log.info("%-22s %6.1fs  memory %.2f -> %.2f GB (peak %.2f)", stage, rows[-1]["seconds"],
                 rss_before, rows[-1]["rss_after_gb"], rows[-1]["peak_gb"])

    mem.mark("read Parquet")
    t, r = time.perf_counter(), mem.now()
    train = pd.read_parquet(ml.DATA / "split=train")
    record("read Parquet", t, r, {"rows": len(train)})

    mem.mark("build features")
    t, r = time.perf_counter(), mem.now()
    train = build_features(train, list(val["station_id"].cat.categories))
    X, y = train[ml.FEATURES], train["empty_t_plus_30"].astype(int)
    record("build features", t, r, {"feature_mb": round(X.memory_usage(deep=True).sum() / 2**20)})

    mem.mark("LightGBM binning")
    t, r = time.perf_counter(), mem.now()
    ds = lgb.Dataset(X, y, params={"max_bin": 255, "verbosity": -1}, free_raw_data=False)
    ds.construct()
    record("LightGBM binning", t, r)

    mem.mark("training")
    stamps = []
    t, r = time.perf_counter(), mem.now()
    booster = lgb.train(params(best), ds, num_boost_round=ROUNDS,
                        callbacks=[lambda env: stamps.append(time.perf_counter())])
    record("training (300 rounds)", t, r)
    per_round = np.diff([t] + stamps)
    pd.DataFrame({"round": np.arange(1, len(per_round) + 1), "seconds": per_round}).to_csv(
        OUT / "round_times.csv", index=False, float_format="%.4f")
    log.info("time per round: median %.3fs, first %.3fs, max %.3fs", np.median(per_round), per_round[0],
             per_round.max())

    mem.mark("prediction")
    t, r = time.perf_counter(), mem.now()
    booster.predict(val[ml.FEATURES])
    record("predict validate (300 trees)", t, r, {"rows": len(val)})

    mem.mark("save and load")
    path = ml.ROOT / "models" / "profile_model.txt"
    t, r = time.perf_counter(), mem.now()
    booster.save_model(str(path))
    record("save model", t, r, {"model_mb": round(path.stat().st_size / 2**20, 1)})
    t, r = time.perf_counter(), mem.now()
    lgb.Booster(model_file=str(path))
    record("load model", t, r)
    del ds, booster
    pd.DataFrame(rows).to_csv(OUT / "stages.csv", index=False)
    return train


def latency(log, val, cfg):
    """Prediction latency against batch size with the registered model."""
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    t = time.perf_counter()
    booster = mlflow.lightgbm.load_model(f"models:/{cfg['mlflow']['registered_model']}@champion")
    load_s = time.perf_counter() - t
    log.info("registered model: %d trees, loaded from MLflow in %.2fs", booster.num_trees(), load_s)
    X = val[ml.FEATURES].sample(n=max(BATCHES), random_state=42)
    Xn = X.assign(station_id=X["station_id"].cat.codes.astype(float)).to_numpy(dtype=np.float64)
    diff = np.abs(booster.predict(X.iloc[:1000]) - booster.predict(Xn[:1000])).max()
    log.info("pandas and numpy inputs give the same predictions (largest difference %.2e)", diff)
    rows = []
    for n in BATCHES:
        reps = max(5, min(200, 20_000 // n))
        for label, data, kw in (("pandas", X.iloc[:n], {}), ("numpy", Xn[:n], {}),
                                ("numpy, 1 thread", Xn[:n], {"num_threads": 1})):
            booster.predict(data, **kw)  # warm-up
            times = []
            for _ in range(reps):
                t = time.perf_counter()
                booster.predict(data, **kw)
                times.append(time.perf_counter() - t)
            med = float(np.median(times))
            rows.append({"batch": n, "input": label, "median_ms": med * 1e3, "us_per_row": med * 1e6 / n})
        log.info("batch %6d: pandas %.2f ms, numpy %.2f ms, numpy 1 thread %.2f ms", n,
                 *[r["median_ms"] for r in rows[-3:]])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "latency.csv", index=False, float_format="%.4f")
    return df, load_s, booster.num_trees()


def variants(log, mem, best, train, val):
    """Mitigations, each trained for 300 rounds on all rows and scored on validate."""
    y = train["empty_t_plus_30"].astype(int)
    yv = val["empty_t_plus_30"].astype(int).to_numpy()
    reg = mlflow.lightgbm.load_model("models:/dublinbikes-empty-t30@champion")
    gain = pd.Series(reg.feature_importance("gain"), index=reg.feature_name()).sort_values(ascending=False)
    top10 = list(gain.index[:10])
    log.info("10 most important features: %s", top10)
    plan = [
        ("baseline (4 threads, 255 bins, 138 leaves, 27 features)", ml.FEATURES, {}, False),
        ("8 threads", ml.FEATURES, {"num_threads": 8}, False),
        ("63 bins", ml.FEATURES, {"max_bin": 63}, False),
        ("31 leaves", ml.FEATURES, {"num_leaves": 31}, False),
        ("10 most important features", top10, {}, False),
        ("float32 input", ml.FEATURES, {}, True),
    ]
    rows = []
    for i, (label, feats, over, f32) in enumerate(plan, 1):
        X = train[feats]
        if f32:
            X = X.astype({c: "float32" for c in feats if c != "station_id" and X[c].dtype == "float64"})
        mem.mark(f"variant {i}")
        t0, r0 = time.perf_counter(), mem.now()
        ds = lgb.Dataset(X, y, params={"max_bin": over.get("max_bin", 255), "verbosity": -1})
        ds.construct()
        bin_s = time.perf_counter() - t0
        t = time.perf_counter()
        booster = lgb.train(params(best, **over), ds, num_boost_round=ROUNDS)
        train_s = time.perf_counter() - t
        t = time.perf_counter()
        p = booster.predict(val[feats])
        pred_s = time.perf_counter() - t
        rows.append({"variant": label, "input_mb": round(X.memory_usage(deep=True).sum() / 2**20),
                     "binning_s": round(bin_s, 1), "training_s": round(train_s, 1), "predict_s": round(pred_s, 1),
                     "peak_gb": round(mem.peak_since(t0), 2), "rss_start_gb": round(r0, 2),
                     "val_average_precision": round(average_precision_score(yv, p), 4)})
        log.info("%d/%d %-55s binning %5.1fs training %5.1fs peak %.2f GB AP %.4f", i, len(plan), label,
                 bin_s, train_s, rows[-1]["peak_gb"], rows[-1]["val_average_precision"])
        del ds, booster, X
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "variants.csv", index=False)
    return df


def plots(mem, lat):
    IMG.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(mem.samples, columns=["t", "gb"])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(s["t"], s["gb"], color=BLUE)
    for (t, label), nxt in zip(mem.marks, [m[0] for m in mem.marks[1:]] + [s["t"].max()]):
        ax.axvline(t, color=GREY, lw=0.8, ls="--")
        if not label.startswith("variant"):
            ax.text(t + 0.5, s["gb"].max() * 0.98, label, fontsize=7, rotation=90, va="top")
    ax.set_xlabel("Seconds since start")
    ax.set_ylabel("Process memory (RSS, GB)")
    ax.set_title("Memory over the profiling run (stages, then the six mitigation runs)")
    fig.tight_layout()
    fig.savefig(IMG / "memory_timeline.png", dpi=130)
    plt.close(fig)

    r = pd.read_csv(OUT / "round_times.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(r["round"], r["seconds"] * 1e3, color=BLUE, lw=0.8)
    a.set_xlabel("Boosting round")
    a.set_ylabel("Milliseconds")
    a.set_title(f"Time per round (9.3M rows, {THREADS} threads)")
    for label, color in (("pandas", ORANGE), ("numpy", BLUE), ("numpy, 1 thread", GREY)):
        d = lat[lat["input"] == label]
        b.loglog(d["batch"], d["us_per_row"], "o-", color=color, label=label, ms=4)
    b.set_xlabel("Rows per prediction call")
    b.set_ylabel("Microseconds per row")
    b.set_title("Prediction cost per row (registered model)")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "rounds_latency.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cprofile", action="store_true",
                        help="only the cProfile pass (run it as a separate process from the main run)")
    args = parser.parse_args()
    log = logs.setup(NAME)
    cfg = ml.load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((ml.RESULTS / "lgbm_best_params.json").read_text())
    mem = Memory()
    try:
        # station categories come from train (115 stations), as in 09-b-train.py
        stations = sorted(pd.read_parquet(ml.DATA / "split=train", columns=["station_id"])["station_id"].unique(),
                          key=int)
        val = ml.load_split("validate", stations)
        if args.cprofile:
            cpu_profile(log, best, val)
            log.info("done")
            return
        mem.start()
        train = stage_profile(log, mem, best, val)
        lat, load_s, trees = latency(log, val, cfg)
        var = variants(log, mem, best, train, val)
        plots(mem, lat)
        ml.write_json(OUT / "summary.json", {"registered_model_trees": trees, "registered_model_load_s": load_s,
                                             "rounds": ROUNDS, "threads": THREADS})
    except Exception as exc:
        logs.log_failure(NAME, error_class=type(exc).__name__, message=str(exc))
        log.exception("failed: %s: %s", type(exc).__name__, exc)
        sys.exit(1)
    finally:
        mem.running = False
    log.info("done")


if __name__ == "__main__":
    main()
