#!/usr/bin/env python3
"""Train and compare models that predict whether a station is empty 30 minutes ahead.

Every model is scored on the validate split (January to March 2026). The test split
is not read here; it is scored once, later, by the evaluation script.

Stages (default: all, in this order):
  baselines  constant rate, "empty now" (persistence), and P(empty | bikes now) lookup
  lr         logistic regression, grid over C, fitted on a 1M-row sample of train
  lgbm       LightGBM, Optuna TPE search, fitted on the same 1M-row sample
  mlp        small neural network check (scikit-learn MLP), 500k-row sample
  final      best LightGBM settings refitted on all 9.3M train rows, logged and
             registered in MLflow as dublinbikes-empty-t30 with alias "candidate"

Each model is one MLflow run in experiment dublinbikes-empty-t30 (searches have one
child run per configuration). Validate scores go to results/validate_scores.json and
results/model_comparison.csv; validate predictions go to models/ for the plots.

    ./src/09-b-train.py                    # all stages
    ./src/09-b-train.py --stages lgbm final
"""

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import optuna
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs
import model_lib as ml

NAME = "09-b-train"
STAGES = ["baselines", "lr", "lgbm", "mlp", "final"]
SCORES = ml.RESULTS / "validate_scores.json"
PRED_DIR = ml.ROOT / "models"
BEST_LGBM = ml.RESULTS / "lgbm_best_params.json"


def preprocessor():
    """Shared by logistic regression and the MLP: impute and scale numbers, one-hot the station,
    hour and day of week. Missing lag readings get an indicator column."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    onehot = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", numeric, ml.NUMERIC),
                              ("cat", onehot, ["station_id", "hour", "day_of_week"])])


class Trainer:
    def __init__(self, log, cfg):
        self.log, self.cfg, self.seed = log, cfg, cfg["seed"]
        self.tags = ml.run_tags(cfg)
        self.scores = ml.json.loads(SCORES.read_text()) if SCORES.exists() else {}
        t = time.time()
        self.train = ml.load_split("train")
        self.val = ml.load_split("validate", list(self.train["station_id"].cat.categories))
        self.y_tr = self.train[cfg["target"]].astype(int).to_numpy()
        self.y_va = self.val[cfg["target"]].astype(int).to_numpy()
        self.tune = ml.sample(self.train, cfg["tuning_sample_rows"], self.seed)
        log.info("loaded train %s rows, validate %s rows, tuning sample %s rows in %.1fs (data version %s)",
                 f"{len(self.train):,}", f"{len(self.val):,}", f"{len(self.tune):,}", time.time() - t,
                 self.tags["data_version"])
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment"])

    # ---- bookkeeping -------------------------------------------------------------------------

    def record(self, name, family, p, fit_s, predict_s, train_rows, params):
        s = ml.score(self.y_va, p)
        s.update({"family": family, "fit_seconds": fit_s, "predict_seconds": predict_s,
                  "train_rows": train_rows, "params": params})
        self.scores[name] = s
        ml.write_json(SCORES, self.scores)
        PRED_DIR.mkdir(exist_ok=True)
        np.save(PRED_DIR / f"val_pred_{name}.npy", np.asarray(p, dtype="float32"))
        self.log.info("%-22s AP %.4f  ROC-AUC %.4f  log loss %.4f  F1 %.4f (thr %.3f)  fit %.1fs",
                      name, s["average_precision"], s["roc_auc"], s["log_loss"], s["f1"], s["threshold"], fit_s)
        return s

    def log_run(self, s, params):
        mlflow.set_tags(self.tags)
        mlflow.log_params({k: v for k, v in params.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in s.items() if isinstance(v, (int, float))})

    # ---- stages ------------------------------------------------------------------------------

    def baselines(self):
        y, val = self.y_tr, self.val
        rate = float(y.mean())
        p_lookup = (pd.Series(y).groupby(self.train["num_bikes_available"].clip(0, 40).to_numpy()).mean())
        candidates = {
            "baseline_constant": (np.full(len(val), rate), {"rate": round(rate, 5)}),
            "baseline_empty_now": ((val["num_bikes_available"] == 0).astype(float).to_numpy(), {"rule": "bikes_now == 0"}),
            "baseline_lookup": (val["num_bikes_available"].clip(0, 40).map(p_lookup).fillna(rate).to_numpy(),
                                {"rule": "P(empty at t+30 | bikes now), from train"}),
        }
        for name, (p, params) in candidates.items():
            with mlflow.start_run(run_name=name):
                s = self.record(name, "baseline", p, 0.0, 0.0, len(self.train), params)
                self.log_run(s, {"model": name, **params})

    def lr(self):
        rows = []
        with mlflow.start_run(run_name="logistic_regression"):
            mlflow.log_artifact(str(ml.CONFIG))
            best = None
            for c in self.cfg["logistic_regression"]["C"]:
                model = Pipeline([("prep", preprocessor()),
                                  ("clf", LogisticRegression(C=c, max_iter=self.cfg["logistic_regression"]["max_iter"]))])
                t = time.time()
                model.fit(self.tune[ml.FEATURES], self.tune[self.cfg["target"]].astype(int))
                fit_s = time.time() - t
                t = time.time()
                p = model.predict_proba(self.val[ml.FEATURES])[:, 1]
                pred_s = time.time() - t
                s = ml.score(self.y_va, p)
                with mlflow.start_run(run_name=f"lr_C={c}", nested=True):
                    self.log_run(s, {"model": "logistic_regression", "C": c, "train_rows": len(self.tune)})
                    mlflow.log_metrics({"fit_seconds": fit_s, "predict_seconds": pred_s})
                rows.append({"C": c, **{k: s[k] for k in ("average_precision", "roc_auc", "log_loss", "f1")},
                             "fit_seconds": fit_s})
                self.log.info("  lr C=%-6s AP %.4f  log loss %.4f  fit %.1fs", c, s["average_precision"],
                              s["log_loss"], fit_s)
                if best is None or s["average_precision"] > best[0]:
                    best = (s["average_precision"], c, p, fit_s, pred_s)
            pd.DataFrame(rows).to_csv(ml.RESULTS / "lr_grid.csv", index=False)
            _, c, p, fit_s, pred_s = best
            s = self.record("logistic_regression", "linear", p, fit_s, pred_s, len(self.tune), {"C": c})
            self.log_run(s, {"model": "logistic_regression", "best_C": c, "train_rows": len(self.tune)})

    def lgbm_params(self, extra):
        return {"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "seed": self.seed,
                "num_threads": 8, "bagging_freq": 1, **extra}

    def lgbm(self):
        cfg = self.cfg["lightgbm"]
        space = cfg["search"]
        target = self.cfg["target"]
        dtrain = lgb.Dataset(self.tune[ml.FEATURES], self.tune[target].astype(int), free_raw_data=False)
        dval = lgb.Dataset(self.val[ml.FEATURES], self.y_va, reference=dtrain, free_raw_data=False)
        trials = cfg["trials"]

        def objective(trial):
            extra = {
                "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
                "num_leaves": trial.suggest_int("num_leaves", *space["num_leaves"], log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", *space["min_child_samples"], log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", *space["feature_fraction"]),
                "bagging_fraction": trial.suggest_float("bagging_fraction", *space["bagging_fraction"]),
                "lambda_l2": trial.suggest_float("lambda_l2", *space["lambda_l2"], log=True),
            }
            t = time.time()
            booster = lgb.train(self.lgbm_params(extra), dtrain, num_boost_round=cfg["max_rounds"], valid_sets=[dval],
                                callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)])
            fit_s = time.time() - t
            p = booster.predict(self.val[ml.FEATURES], num_iteration=booster.best_iteration)
            s = ml.score(self.y_va, p)
            with mlflow.start_run(run_name=f"lgbm_trial_{trial.number:02d}", nested=True):
                self.log_run(s, {"model": "lightgbm", **extra, "rounds": booster.best_iteration,
                                 "train_rows": len(self.tune)})
                mlflow.log_metric("fit_seconds", fit_s)
            trial.set_user_attr("rounds", booster.best_iteration)
            trial.set_user_attr("fit_seconds", fit_s)
            trial.set_user_attr("log_loss", s["log_loss"])
            self.log.info("  lgbm trial %2d/%d AP %.4f  log loss %.4f  rounds %4d  fit %.1fs",
                          trial.number + 1, trials, s["average_precision"], s["log_loss"],
                          booster.best_iteration, fit_s)
            return s["average_precision"]

        with mlflow.start_run(run_name="lightgbm_search"):
            mlflow.log_artifact(str(ml.CONFIG))
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
            t = time.time()
            study.optimize(objective, n_trials=trials, catch=(Exception,),
                           callbacks=[lambda st, tr: tr.state.name == "FAIL" and logs.log_failure(
                               NAME, stage="lgbm", trial=tr.number, params=tr.params)])
            search_s = time.time() - t
            df = study.trials_dataframe()
            df.to_csv(ml.RESULTS / "lgbm_optuna_trials.csv", index=False)
            best = study.best_trial
            ml.write_json(BEST_LGBM, {**best.params, "rounds": best.user_attrs["rounds"]})
            self.log.info("search done in %.0fs; best trial %d AP %.4f %s", search_s, best.number, best.value,
                          best.params)
            booster = lgb.train(self.lgbm_params(best.params), dtrain, num_boost_round=best.user_attrs["rounds"])
            t = time.time()
            p = booster.predict(self.val[ml.FEATURES])
            pred_s = time.time() - t
            s = self.record("lightgbm_1M", "boosted_trees", p, best.user_attrs["fit_seconds"], pred_s,
                            len(self.tune), {**best.params, "rounds": best.user_attrs["rounds"]})
            self.log_run(s, {"model": "lightgbm", "best_trial": best.number, "trials": trials,
                             "train_rows": len(self.tune), **best.params})
            mlflow.log_metric("search_seconds", search_s)
            self.plot_search(df)
            mlflow.log_artifact(str(ml.IMAGES / "optuna_history.png"))

    def mlp(self):
        cfg = self.cfg["mlp"]
        data = ml.sample(self.train, self.cfg["mlp_sample_rows"], self.seed)
        model = Pipeline([("prep", preprocessor()),
                          ("clf", MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden_layer_sizes"]), alpha=cfg["alpha"],
                                                batch_size=cfg["batch_size"], max_iter=cfg["max_iter"],
                                                early_stopping=True, random_state=self.seed))])
        with mlflow.start_run(run_name="mlp"):
            t = time.time()
            model.fit(data[ml.FEATURES], data[self.cfg["target"]].astype(int))
            fit_s = time.time() - t
            t = time.time()
            p = model.predict_proba(self.val[ml.FEATURES])[:, 1]
            pred_s = time.time() - t
            params = {"hidden_layer_sizes": str(cfg["hidden_layer_sizes"]), "alpha": cfg["alpha"],
                      "epochs": model.named_steps["clf"].n_iter_}
            s = self.record("mlp", "neural_network", p, fit_s, pred_s, len(data), params)
            self.log_run(s, {"model": "mlp", "train_rows": len(data), **params})

    def final(self):
        best = ml.json.loads(BEST_LGBM.read_text())
        params = {k: v for k, v in best.items() if k != "rounds"}
        cfg = self.cfg["lightgbm"]
        dtrain = lgb.Dataset(self.train[ml.FEATURES], self.y_tr)
        dval = lgb.Dataset(self.val[ml.FEATURES], self.y_va, reference=dtrain)
        with mlflow.start_run(run_name="lightgbm_final") as run:
            t = time.time()
            booster = lgb.train(self.lgbm_params(params), dtrain, num_boost_round=cfg["max_rounds"], valid_sets=[dval],
                                callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False),
                                           lgb.log_evaluation(100)])
            fit_s = time.time() - t
            t = time.time()
            p = booster.predict(self.val[ml.FEATURES], num_iteration=booster.best_iteration)
            pred_s = time.time() - t
            s = self.record("lightgbm_full", "boosted_trees", p, fit_s, pred_s, len(self.train),
                            {**params, "rounds": booster.best_iteration})
            self.log_run(s, {"model": "lightgbm", "train_rows": len(self.train), "rounds": booster.best_iteration,
                             **params})
            mlflow.log_artifact(str(ml.CONFIG))
            self.plot_importance(booster)
            mlflow.log_artifact(str(ml.IMAGES / "feature_importance.png"))
            name = self.cfg["mlflow"]["registered_model"]
            info = mlflow.lightgbm.log_model(booster, name="model", registered_model_name=name)
            client = MlflowClient()
            version = info.registered_model_version
            client.set_registered_model_alias(name, "candidate", version)
            for k, v in {"threshold": s["threshold"], "data_version": self.tags["data_version"],
                         "git_commit": self.tags["git_commit"], "val_average_precision": s["average_precision"]}.items():
                client.set_model_version_tag(name, version, k, str(v))
            self.log.info("registered %s version %s (run %s) with alias candidate", name, version, run.info.run_id)

    # ---- outputs -----------------------------------------------------------------------------

    def plot_search(self, df):
        ml.IMAGES.mkdir(parents=True, exist_ok=True)
        done = df[df["state"] == "COMPLETE"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(done["number"], done["value"], s=18, color="#2a6f97", label="trial")
        ax.plot(done["number"], done["value"].cummax(), color="#e07a5f", label="best so far")
        ax.set_xlabel("Optuna trial")
        ax.set_ylabel("Validate average precision")
        ax.set_title("LightGBM hyperparameter search (1M-row sample)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(ml.IMAGES / "optuna_history.png", dpi=130)
        plt.close(fig)

    def plot_importance(self, booster):
        ml.IMAGES.mkdir(parents=True, exist_ok=True)
        gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
        gain = (gain / gain.sum()).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(gain.index, gain.values, color="#2a6f97")
        ax.set_xlabel("Share of total gain")
        ax.set_title("LightGBM feature importance (15 largest)")
        fig.tight_layout()
        fig.savefig(ml.IMAGES / "feature_importance.png", dpi=130)
        plt.close(fig)

    def write_comparison(self):
        rows = [{"model": k, **{c: v[c] for c in ("family", "average_precision", "roc_auc", "log_loss", "brier", "f1",
                                                  "precision", "recall", "threshold", "fit_seconds",
                                                  "predict_seconds", "train_rows")}}
                for k, v in self.scores.items()]
        df = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
        df.to_csv(ml.RESULTS / "model_comparison.csv", index=False, float_format="%.4f")
        fig, ax = plt.subplots(figsize=(7, 5))
        for name in df["model"]:
            path = PRED_DIR / f"val_pred_{name}.npy"
            if name == "baseline_constant" or not path.exists():
                continue
            prec, rec, _ = precision_recall_curve(self.y_va, np.load(path))
            ax.plot(rec, prec, label=f"{name} (AP {self.scores[name]['average_precision']:.3f})")
        ax.axhline(self.y_va.mean(), color="grey", ls="--", lw=1, label=f"constant rate (AP {self.y_va.mean():.3f})")
        ax.set_xlabel("Recall (station empty at t+30)")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-recall on validate (Jan to Mar 2026)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        ml.IMAGES.mkdir(parents=True, exist_ok=True)
        fig.savefig(ml.IMAGES / "pr_curves_validate.png", dpi=130)
        plt.close(fig)
        self.log.info("wrote results/model_comparison.csv and images/m3/pr_curves_validate.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    log = logs.setup(NAME)
    cfg = ml.load_config()
    ml.RESULTS.mkdir(exist_ok=True)
    trainer = Trainer(log, cfg)
    for stage in STAGES:
        if stage not in args.stages:
            continue
        log.info("stage %s", stage)
        t = time.time()
        try:
            getattr(trainer, stage)()
        except Exception as exc:
            logs.log_failure(NAME, stage=stage, error_class=type(exc).__name__, message=str(exc))
            log.exception("stage %s failed: %s: %s", stage, type(exc).__name__, exc)
            sys.exit(1)
        log.info("stage %s done in %.0fs", stage, time.time() - t)
    trainer.write_comparison()


if __name__ == "__main__":
    main()
