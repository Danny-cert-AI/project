---
title: "Milestone 3 — Model Training, Experimentation and Analysis"
subtitle: "Dublin Bikes station availability prediction"
---

Repository: <https://github.com/Danny-cert-AI/project> (branch `milestone3`)

## 1. Changes since Milestone 2

1. **Dependencies for model training.** scikit-learn 1.9.1, LightGBM 4.7.0, Optuna 5.1.0 and MLflow 3.18.0
   were added to `requirements.txt`, and `requirements.lock` was regenerated with `pip freeze` on Python
   3.14.10. On macOS, LightGBM also needs the OpenMP runtime (`brew install libomp`); this is now in the
   README setup steps.
2. **`.gitignore` added.** The ignore rules were previously only in a local git setting, so a fresh clone
   had none. The committed `.gitignore` keeps raw data, logs, models and the MLflow store out of git, and
   allows the exported experiment results in `results/`.
3. **Corrections to MILESTONE2.md.** It said the stage logs were committed; they are written to `logs/`,
   which is not committed. It gave 12,112,109 as the row count after cleaning; that is the count after
   feature extraction and splitting. The count after cleaning is 14,377,748.

## 2. AI model selection

**Task.** For a station at a given reading, predict whether it will be empty (zero bikes) 30 minutes later
(`empty_t_plus_30`). This is a binary classification with a 10.4% positive rate in train and 9.0% in
validate. The bike-count regression target from Milestone 2 is not modelled in this milestone.

**Data properties.** The data is tabular: 9,330,011 training rows, 26 numeric features and one
categorical feature (`station_id`, 115 stations). The numeric features are the current reading, nine
lagged bike counts (5 minutes to 24 hours earlier), 1-hour and 6-hour rolling means and standard
deviations, calendar fields, station capacity and location, and two derived features added in
`src/model_lib.py`: occupancy (bikes divided by capacity) and the change in bikes over the last 30
minutes. Lagged readings are missing where a station did not report, so models must handle gaps.

**Metric.** Because only about 1 reading in 10 is positive, accuracy is not informative (predicting
"never empty" is 91% accurate on validate). Models are compared on **average precision** (the area under
the precision-recall curve) on validate. Log loss, ROC-AUC and the Brier score are also reported, and
F1, precision and recall at the threshold that gives the best F1 on validate.

**Models compared.**

| Model | Why it was included |
|---|---|
| Constant rate | Lower bound: predicts the training positive rate for every reading |
| "Empty now" baseline | Persistence: predicts empty at t+30 if the station is empty now. Any model must beat this to be useful |
| Lookup baseline | P(empty at t+30 given the current bike count), estimated from train. A calibrated version of persistence |
| Logistic regression | Linear model, fast and interpretable. Numeric features imputed and scaled, station, hour and day of week one-hot encoded |
| LightGBM (gradient-boosted trees) | Usually the strongest model family on tabular data; handles missing values and the station category natively and finds interactions (for example station × hour) without hand-made features |
| Small neural network (MLP) | A check on whether a neural network adds anything; same preprocessing as logistic regression |

Larger neural networks and transformers were not tried. With 27 tabular features there is no sequence or
image structure for them to exploit, and they cost far more to train and tune.

## 3. Hyperparameter optimisation

**Validation scheme.** The split is by date, as in Milestone 1: train is 2 May 2024 to 31 December 2025,
validate is January to March 2026, test is April to June 2026. Every model is fitted on train and scored on
validate. The test split is not read by the training script (`src/09-b-train.py`); it is scored once, after
the model has been chosen. Validate is also used for LightGBM early stopping, which makes the validate
scores slightly optimistic; the untouched test score in section 5 measures this.

**Training sample.** The searches fit each configuration on a random sample of 1,000,000 training rows
(seed 42); the MLP used 500,000 rows. The chosen LightGBM settings are then refitted on all 9,330,011
rows.

| Model | Hyperparameters and range | Strategy |
|---|---|---|
| Logistic regression | C: 0.01, 0.1, 1, 10 | Grid search: 4 fits of about 8 seconds each, so every value can be tried |
| LightGBM | learning rate 0.02–0.3 (log scale); leaves 15–255 (log); minimum rows per leaf 20–1,000 (log); feature fraction 0.5–1.0; bagging fraction 0.5–1.0; L2 penalty 0.001–10 (log); rounds set by early stopping (patience 50, maximum 2,000) | Bayesian optimisation with Optuna's TPE sampler, 40 trials. Six settings make a grid too large (3 values each would be 729 fits); TPE uses earlier trials to choose the next one |
| MLP | Not tuned: two hidden layers (64, 32), L2 penalty 0.0001, batch size 1,024, early stopping | None: one configuration, as a check |

**Results.**

| Model | Best setting | Validate average precision | Validate log loss |
|---|---|---|---|
| Logistic regression | C = 0.1 | 0.7612 | 0.1254 |
| LightGBM | Trial 29 (Optuna numbers trials from 0) | 0.8802 | 0.0879 |

Logistic regression is insensitive to C: the four values score between 0.7587 and 0.7612. The best
LightGBM trial used learning rate 0.0216, 138 leaves, 247 minimum rows per leaf, feature fraction 0.67,
bagging fraction 0.71 and L2 penalty 0.59, with 835 rounds. All 40 trials completed, and their
average precision ranged from 0.8769 to 0.8802; 38 of the 40 were within 0.002 of the best. Within this
search range the LightGBM settings make little difference, so a wider search is unlikely to help; more
informative features are the better route to improvement (section 9).

![LightGBM search: validate average precision per Optuna trial](images/m3/optuna_history.png)

## 4. MLOps and experiment tracking

Experiments are tracked with **MLflow 3.18.0**, using a local SQLite store (`mlflow.db`, not committed)
in the experiment `dublinbikes-empty-t30`.

- **One run per model**, with one nested child run per configuration for the logistic regression grid
  and the 40 LightGBM trials (51 runs in total: 3 baselines, 5 for logistic regression, 41 for LightGBM, 1 MLP and the final refit).
- **Logged on each run:** model type, hyperparameters, number of training rows, number of boosting
  rounds; validate average precision, ROC-AUC, log loss, Brier score, F1, precision, recall and the F1
  threshold; fit and prediction time.
- **Lineage tags on each run:** git commit, data version (`e57992970881`, the SHA256 prefix of
  `datasets/processed.manifest.json`, which lists every Parquet shard with its MD5 and Cloud Storage
  generation), seed, Python, scikit-learn and LightGBM versions, CPU, cores, RAM and "CPU only".
- **Artifacts:** `config/train.yaml` (all search spaces and sample sizes), the Optuna history plot, the
  feature importance plot and the final LightGBM model.
- **Model registry:** the final model is registered as `dublinbikes-empty-t30` and given the alias
  `candidate`. The model version is tagged with its F1 threshold, data version, git commit and validate
  average precision. Milestone 4's inference service will load the model by this alias.

Because the MLflow store is local, the results are also exported to the repository:
`results/model_comparison.csv`, `results/lr_grid.csv`, `results/lgbm_optuna_trials.csv`,
`results/lgbm_best_params.json` and `results/validate_scores.json`.

Docker and Kubernetes are not used yet: there is no service to deploy until Milestone 4. The pinned
`requirements.lock` rebuilds the environment.

## 5. Analysis and conclusions

*To be completed in step 2.*

## 6. Compute architecture

*To be completed in step 2.*

## 7. Reproducibility

- **Data:** the processed Parquet shards in `gs://setu-dhi-03-dublinbikes-raw/processed/`, produced by
  the Milestone 1 and 2 pipeline. `src/09-a-fetch.py` downloads them, checks every file's MD5 against
  Cloud Storage and writes `datasets/processed.manifest.json` (committed). Data version `e57992970881`.
- **Code:** every MLflow run records the git commit it ran from.
- **Configuration:** search spaces, sample sizes, seed and MLflow names are in `config/train.yaml`,
  which is also logged with each run.
- **Randomness:** seed 42 for the training samples, the Optuna sampler, LightGBM and the MLP.
- **Environment:** Python 3.14.10; all packages pinned in `requirements.lock`. On macOS, LightGBM also
  needs `brew install libomp`.

To reproduce the results, from the project root with the virtual environment active:

```sh
export GOOGLE_APPLICATION_CREDENTIALS=~/.config/setu-gcp/setu-dhi-03-admin.json
./src/09-a-fetch.py        # download and verify the Parquet shards
./src/09-b-train.py        # all models, about 30 minutes on an Apple M2
./src/09-c-compute.py      # timing measurements for section 6
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

## 8. Model card

*To be completed in step 4.*

## 9. Error analysis and model weaknesses

*To be completed in step 3.*

## 10. Use of generative AI

*To be completed in step 4.*
