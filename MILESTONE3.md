---
title: "Milestone 3 — Model Training, Experimentation and Analysis"
subtitle: "Dublin Bikes station availability prediction"
---

Repository: <https://github.com/Danny-cert-AI/project>

## 1. Changes since Milestone 2

1.  **Dependencies for model training.** scikit-learn 1.9.1, LightGBM 4.7.0, Optuna 5.1.0 and MLflow 3.18.0 were added to `requirements.txt`, and `requirements.lock` was regenerated with `pip freeze`.
2.  `.gitignore` **added.** The ignore rules were previously only in a local git setting
3.  **Corrections to MILESTONE2.md.** It said the stage logs were committed which was incorrect.

## 2. AI model selection

**Task.** For a station at a given reading, predict whether it will be empty (zero bikes) 30 minutes later (`empty_t_plus_30`). This is a binary classification with a 10.4% positive rate in train and 9.0% in validate. The bike-count regression target from Milestone 2 is not modelled in this milestone.

**Data properties.** 9,330,011 training rows, 26 numeric features and one categorical feature (`station_id`, 115 stations).

**Metric.** Because only about 1 reading in 10 is positive, accuracy is not informative (predicting “never empty” is 91% accurate on validate). Models are compared on **average precision** (the area under the precision-recall curve) on validate.

**Models compared.**

| Model | Why it was included |
|----|----|
| Constant rate | Lower bound: predicts the training positive rate for every reading |
| “Empty now” baseline |  |
| Lookup baseline | P(empty at t+30 given the current bike count), estimated from train. A calibrated version of persistence |
| Logistic regression | Linear model, fast and interpretable. Numeric features imputed and scaled, station, hour and day of week one-hot encoded |
| LightGBM (gradient-boosted trees) | Usually the strongest model family on tabular data; handles missing values and the station category natively and finds interactions (for example station × hour) without hand-made features |
| Small neural network (MLP) | A check on whether a neural network adds anything; same preprocessing as logistic regression |

## 3. Hyperparameter optimisation

**Validation scheme.** The split is by date, as in Milestone 1: train is 2 May 2024 to 31 December 2025, validate is January to March 2026, test is April to June 2026. Every model is fitted on train and scored on validate. The test split is not read by the training script (`src/09-b-train.py`); it is scored once, after the model has been chosen.

**Training sample.** A random sample of 1,000,000 training rows.

| Model | Hyperparameters and range | Strategy |
|----|----|----|
| Logistic regression | C: 0.01, 0.1, 1, 10 | Grid search: 4 fits of about 8 seconds each, so every value can be tried |
| LightGBM | learning rate 0.02–0.3 (log scale); leaves 15–255 (log) | Bayesian optimisation with Optuna’s TPE sampler. |
| MLP | Not tuned: two hidden layers (64, 32), L2 penalty 0.0001, batch size 1,024, early stopping | None: one configuration, as a check |

**Results.**

| Model | Best setting | Validate average precision | Validate log loss |
|----|----|----|----|
| Logistic regression | C = 0.1 | 0.7612 | 0.1254 |
| LightGBM | Trial 29 (Optuna numbers trials from 0) | 0.8802 | 0.0879 |

![LightGBM search: validate average precision per Optuna trial](images/m3/optuna_history.png)

<figure>

![The 40 trials in MLflow’s run comparison: three of the six settings against validate average precision (0.8769 to 0.8802)](images/m3/mlflow_optuna_trials.png)

<figcaption><p>The 40 trials in MLflow’s run comparison</p></figcaption>
</figure>

## 4. MLOps and experiment tracking

Experiments are tracked with **MLflow 3.18.0**, using a local SQLite store (`mlflow.db`, not committed) in the experiment `dublinbikes-empty-t30`.

<figure>

![MLflow: the training runs with validate metrics and data version (51 runs; searches collapsed)](images/m3/mlflow_runs.png)

<figcaption><p>MLflow: the training runs (51 runs)</p></figcaption>
</figure>

<figure>

![MLflow model registry: version 1 with aliases candidate and champion and its tags](images/m3/mlflow_registry.png)

<figcaption><p>MLflow model registry: version 1</p></figcaption>
</figure>

Because the MLflow store is local, the results are also exported to the repository: `results/model_comparison.csv`, `results/lr_grid.csv`, `results/lgbm_optuna_trials.csv`, `results/lgbm_best_params.json` and `results/validate_scores.json`.

## 5. Analysis and conclusions

**Validate results** (January to March 2026, 1,260,240 readings, 8.96% empty at t+30), from `results/model_comparison.csv`. F1 is at each model’s F1-best threshold on validate.

| Model (training rows) | Average precision | Log loss | ROC-AUC | F1 | Fit time |
|----|----|----|----|----|----|
| LightGBM (9,330,011, full train) | **0.8828** | **0.0866** | **0.9849** | **0.7944** | 226 s |
| LightGBM (1,000,000 sample) | 0.8802 | 0.0879 | 0.9843 | 0.7919 | 42 s |
| MLP (500,000 sample) | 0.8669 | 0.0928 | 0.9827 | 0.7825 | 22 s |
| Logistic regression (1,000,000 sample) | 0.7612 | 0.1254 | 0.9713 | 0.7625 | 7 s |
| Lookup baseline (9,330,011) | 0.7130 | 0.1134 | 0.9689 | 0.7827 | – |
| “Empty now” baseline | 0.6323 | 0.6259 | 0.8798 | 0.7827 | – |
| Constant rate | 0.0896 | 0.3027 | 0.5000 | 0.1644 | – |

<figure>

![Precision-recall curves on validate](images/m3/pr_curves_validate.png)

<figcaption aria-hidden="true"><p>Precision-recall curves on validate</p></figcaption>
</figure>

**Observations.**

1.  **The current reading is a strong baseline.** Predicting “empty in 30 minutes if empty now” already gives F1 0.783. Most stations that are empty stay empty for the next half hour.
2.  **LightGBM is the best model on average precision.**
3.  **The MLP comes close to LightGBM** (average precision 0.867 against 0.880 on similar sample sizes), which shows the gain comes from modelling non-linear effects rather than from the tree method itself.
4.  **More data helps only a little.** Refitting LightGBM on all 9.3M rows instead of 1M raises average precision from 0.8802 to 0.8828 and costs 5.4 times the training time (226 s against 42 s).

![LightGBM feature importance](images/m3/feature_importance.png)

LightGBM feature importance

**Decision.** The LightGBM model trained on all 9.3M rows is selected: it has the best validate average precision.

**Test result** (April to June 2026, 1,521,858 readings, 10.11% empty at t+30). After the model and its threshold were fixed, the test split was scored once by `src/10-evaluate.py`, which loads the model from the MLflow registry. `results/test_scores.json` records the result, and the script refuses to score test again while that file exists. The 95% intervals come from 200 bootstrap resamples of the 91 test days (whole days are resampled, because readings on the same day are not independent).

| Model | Average precision (95% interval) | Log loss | F1 | Precision | Recall |
|----|----|----|----|----|----|
| LightGBM | **0.8659** (0.8608 to 0.8718) | **0.1035** | **0.7760** | 0.7726 | 0.7794 |
| Lookup baseline | 0.6908 (0.6826 to 0.6995) | 0.1333 | 0.7608 | 0.7630 | 0.7586 |
| “Empty now” baseline | 0.6032 (0.5937 to 0.6136) | 0.7777 | 0.7608 | 0.7630 | 0.7586 |

- LightGBM’s test average precision is 0.017 lower than on validate (0.8659 against 0.8828). 6. Compute architecture

All training ran on the CPU of a laptop: an Apple M2 with 8 cores (4 performance and 4 efficiency cores) and 16 GB of memory. No GPU was used.

**Why a CPU is sufficient.**

- **The data fits in memory.** The training split is 1.9 GB as a pandas DataFrame, loaded once from Parquet in under 3 seconds. Max memory of the timing script, which holds the whole training split, was 5.0 GB at 1M rows and 6.2 GB at 9.3M rows, well under 16 GB
- **The workloads are short.** The full LightGBM search (40 trials on 1M rows) took 27 minutes. The final model on all 9.3M rows took 226 seconds. Logistic regression fits took about 8 seconds and the MLP 22 seconds.
- **The models do not benefit from a GPU here.**
- **Measurements** (`src/09-c-compute.py`, `results/compute_timing.csv`). LightGBM with the chosen settings and a fixed 300 rounds, so every run does the same work:

| Experiment        | Setting   | Fit time | Speed-up |
|-------------------|-----------|----------|----------|
| Threads (1M rows) | 1 thread  | 21.7 s   | 1.00×    |
|                   | 2 threads | 13.2 s   | 1.64×    |
|                   | 4 threads | 9.4 s    | 2.30×    |
|                   | 8 threads | 11.1 s   | 1.96×    |
| Rows (8 threads)  | 250,000   | 6.4 s    |          |
|                   | 1,000,000 | 10.9 s   |          |
|                   | 4,000,000 | 33.1 s   |          |
|                   | 9,330,011 | 56.8 s   |          |

<figure>

![Training time against threads and rows](images/m3/compute_timing.png)

<figcaption aria-hidden="true"><p>Training time against threads and rows</p></figcaption>
</figure>

**Observations.**

1.  **8 threads is slower than 4 on this machine.** Because this was unexpected, the 4- and 8-thread runs were repeated three more times.The M2 has 4 performance and 4 efficiency cores; with 8 threads the performance cores likely wait for the slower efficiency cores at each synchronisation step
2.  **Parallel speed-up is far from ideal.** Even at 4 threads the speed-up is 2.3×, not 4×.
3.  **Better use of the cores.** Since one training run cannot use all 8 cores well, the Optuna search could run two trials at a time with 4 threads each. This was not done, because 27 minutes was acceptable, but it is the obvious next step if the search grows.

## 7. Reproducibility

- **Data:** the processed Parquet shards in `gs://setu-dhi-03-dublinbikes-raw/processed/`, produced by the Milestone 1 and 2 pipeline. `src/09-a-fetch.py` downloads them, checks every file’s MD5 against Cloud Storage and writes `datasets/processed.manifest.json` (committed). Data version `e57992970881`.
- **Code:** every MLflow run records the git commit it ran from.
- **Configuration:** search spaces, sample sizes, seed and MLflow names are in `config/train.yaml`, which is also logged with each run.
- **Randomness:** seed 42 for the training samples, the Optuna sampler, LightGBM and the MLP.
- **Environment:** Python 3.14.10; all packages pinned in `requirements.lock`. On macOS, LightGBM also needs `brew install libomp`.

To reproduce the results, from the project root with the virtual environment active:

    export GOOGLE_APPLICATION_CREDENTIALS=~/.config/setu-gcp/setu-dhi-03-admin.json
    ./src/09-a-fetch.py        # download and verify the Parquet shards
    ./src/09-b-train.py        # all models, about 30 minutes on an Apple M2
    ./src/09-c-compute.py      # timing measurements for section 6
    ./src/10-evaluate.py       # test score (once) and error analysis
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs

## 8. Model card

The full card is `MODEL_CARD.md` in the repository. Short version:

| Field | Value |
|----|----|
| Model | `dublinbikes-empty-t30` version 1 (MLflow aliases `candidate` and `champion`): LightGBM, 1,201 rounds, threshold 0.414 |
| Task | Probability that a Dublin Bikes station has zero bikes 30 minutes after a reading |
| Intended users | Riders choosing a station; the operator planning where to move bikes. Academic project |
| Training data | data.gov.ie Dublin Bikes history (CC-BY 4.0); train 2 May 2024 to 31 December 2025, 9,330,011 readings, 115 stations; data version `e57992970881` |
| Features | 27: current reading, 9 lags, rolling means and standard deviations, calendar, station and location, occupancy, 30-minute change |
| Evaluation | Average precision (selection metric |
| Test result (April to June 2026) | Average precision 0.866 (95% interval 0.861 to 0.872), F1 0.776, precision 0.773, recall 0.779; lookup baseline 0.691 |
| Known limitations | Misses most stations about to become empty (recall 16%) and most refills; weaker at rush hour, at rarely-empty stations and after reporting gaps |
| Ethics | No personal data. |
| Version | trained 3 December 2026 on an Apple M2 CPU in 226 seconds |

**Possible improvements**, in the order I would try them:

1.  Add features that describe the rate of change: bikes taken and returned in the last 5, 10 and 15 minutes, and the time since the station was last empty or full. These target the “becomes empty” errors.
2.  Add the state of neighbouring stations, since riders who find one station empty move to the next.
3.  Add weather (rain reduces cycling popularity).

## 10. Use of generative AI

**Tool:** Claude Code (Anthropic), using the Claude Opus 5.5 model.

**What it was used for:**

- Writing the code for this milestone: `src/09-a-fetch.py`, `src/09-b-train.py`, `src/09-c-compute.py`, `src/10-evaluate.py`, `src/model_lib.py`, `src/make-report.sh` and `config/train.yaml`.

I decided the scope and order of the work, and I am responsible for the submitted code, results and report.
