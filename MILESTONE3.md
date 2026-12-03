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
|-------------------------|---------------------------------------------------------------------------|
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
|------------------|-----------------------------------------------|-----------------------------------|
| Logistic regression | C: 0.01, 0.1, 1, 10 | Grid search: 4 fits of about 8 seconds each, so every value can be tried |
| LightGBM | learning rate 0.02–0.3 (log scale); leaves 15–255 (log); minimum rows per leaf 20–1,000 (log); feature fraction 0.5–1.0; bagging fraction 0.5–1.0; L2 penalty 0.001–10 (log); rounds set by early stopping (patience 50, maximum 2,000) | Bayesian optimisation with Optuna's TPE sampler, 40 trials. Six settings make a grid too large (3 values each would be 729 fits); TPE uses earlier trials to choose the next one |
| MLP | Not tuned: two hidden layers (64, 32), L2 penalty 0.0001, batch size 1,024, early stopping | None: one configuration, as a check |

**Results.**

| Model | Best setting | Validate average precision | Validate log loss |
|----------------------|--------------------------------------|--------------------|--------------------|
| Logistic regression | C = 0.1 | 0.7612 | 0.1254 |
| LightGBM | Trial 29 (Optuna numbers trials from 0) | 0.8802 | 0.0879 |

Logistic regression is insensitive to C: the four values score between 0.7587 and 0.7612. The best
LightGBM trial used learning rate 0.0216, 138 leaves, 247 minimum rows per leaf, feature fraction 0.67,
bagging fraction 0.71 and L2 penalty 0.59, with 835 rounds. All 40 trials completed, and their
average precision ranged from 0.8769 to 0.8802; 38 of the 40 were within 0.002 of the best. Within this
search range the LightGBM settings make little difference, so a wider search is unlikely to help; more
informative features are the better route to improvement (section 9).

![LightGBM search: validate average precision per Optuna trial](images/m3/optuna_history.png)

![The 40 trials in MLflow's run comparison: three of the six settings against validate average precision (0.8769 to 0.8802)](images/m3/mlflow_optuna_trials.png)

## 4. MLOps and experiment tracking

Experiments are tracked with **MLflow 3.18.0**, using a local SQLite store (`mlflow.db`, not committed)
in the experiment `dublinbikes-empty-t30`.

- **One run per model**, with one nested child run per configuration for the logistic regression grid
  and the 40 LightGBM trials (51 training runs: 3 baselines, 5 for logistic regression, 41 for LightGBM, 1 MLP and the final refit),
  plus one `test_evaluation` run that records the single test score.
- **Logged on each run:** model type, hyperparameters, number of training rows, number of boosting
  rounds; validate average precision, ROC-AUC, log loss, Brier score, F1, precision, recall and the F1
  threshold; fit and prediction time.
- **Lineage tags on each run:** git commit, data version (`e57992970881`, the SHA256 prefix of
  `datasets/processed.manifest.json`, which lists every Parquet shard with its MD5 and Cloud Storage
  generation), seed, Python, scikit-learn and LightGBM versions, CPU, cores, RAM and "CPU only".
  The training runs carry the tag `d3d8349-dirty`: they ran from uncommitted code on top of commit
  `d3d8349`. That code was committed unchanged straight afterwards as `b2e3ae4`; the compute runs
  (section 6) carry `b2e3ae4`.
- **Artifacts:** `config/train.yaml` (all search spaces and sample sizes), the Optuna history plot, the
  feature importance plot and the final LightGBM model.
- **Model registry:** the final model is registered as `dublinbikes-empty-t30` and given the alias
  `candidate`. The model version is tagged with its F1 threshold, data version, git commit and validate
  average precision. After the test evaluation (section 5) it also received the alias `champion` and a
  `test_average_precision` tag. Milestone 4's inference service will load the model by the `champion`
  alias, so a retrained model can replace it by moving the alias, and moving it back restores the old one.

![MLflow: the training runs with validate metrics and data version (51 runs; searches collapsed)](images/m3/mlflow_runs.png)

![MLflow model registry: version 1 with aliases candidate and champion and its tags](images/m3/mlflow_registry.png)

Because the MLflow store is local, the results are also exported to the repository:
`results/model_comparison.csv`, `results/lr_grid.csv`, `results/lgbm_optuna_trials.csv`,
`results/lgbm_best_params.json` and `results/validate_scores.json`.

Docker and Kubernetes are not used yet: there is no service to deploy until Milestone 4. The pinned
`requirements.lock` rebuilds the environment.

## 5. Analysis and conclusions

**Validate results** (January to March 2026, 1,260,240 readings, 8.96% empty at t+30), from
`results/model_comparison.csv`. F1 is at each model's F1-best threshold on validate.

| Model (training rows) | Average precision | Log loss | ROC-AUC | F1 | Fit time |
|----------------------------------|-------------|-----------|-----------|-----------|-----------|
| LightGBM (9,330,011, full train) | **0.8828** | **0.0866** | **0.9849** | **0.7944** | 226 s |
| LightGBM (1,000,000 sample) | 0.8802 | 0.0879 | 0.9843 | 0.7919 | 42 s |
| MLP (500,000 sample) | 0.8669 | 0.0928 | 0.9827 | 0.7825 | 22 s |
| Logistic regression (1,000,000 sample) | 0.7612 | 0.1254 | 0.9713 | 0.7625 | 7 s |
| Lookup baseline (9,330,011) | 0.7130 | 0.1134 | 0.9689 | 0.7827 | – |
| "Empty now" baseline | 0.6323 | 0.6259 | 0.8798 | 0.7827 | – |
| Constant rate | 0.0896 | 0.3027 | 0.5000 | 0.1644 | – |

At its F1-best threshold (0.414) the selected LightGBM model has precision 0.798 and recall 0.791; the
"empty now" baseline has precision 0.785 and recall 0.781. The full table, including the Brier score,
precision, recall and prediction time, is in `results/model_comparison.csv`.

![Precision-recall curves on validate](images/m3/pr_curves_validate.png)

**Observations.**

1. **The current reading is a strong baseline.** Predicting "empty in 30 minutes if empty now" already
   gives F1 0.783. Most stations that are empty stay empty for the next half hour.
2. **LightGBM is the best model on average precision, ROC-AUC, log loss, Brier score and F1** (the MLP
   has slightly higher recall at its own threshold), but its gain is not even across thresholds. At the
   F1-best threshold it improves F1 only from 0.783 to 0.794. The larger gain is in ranking: average
   precision rises from 0.713 (lookup baseline) to 0.883. The precision-recall curves show where: LightGBM
   keeps precision at or above 0.9 up to 61% recall, while the lookup baseline never reaches 0.9, so the
   model's most confident "will be empty" predictions are reliable. At 90% recall its precision is 0.658
   against 0.533 for the lookup baseline. At 78% recall, where the "empty now" rule sits, the gain is small
   (precision 0.809 against 0.785).
3. **Logistic regression is worse than the lookup baseline** on log loss (0.125 against 0.113) and F1,
   although its average precision is higher. Its most confident predictions are less precise than its
   middle range (the dip at the left of its curve): the probability of becoming empty changes sharply in
   the last few bikes, which a linear model on scaled counts cannot represent.
4. **The MLP comes close to LightGBM** (average precision 0.867 against 0.880 on similar sample sizes),
   which shows the gain comes from modelling non-linear effects rather than from the tree method itself.
   It was not tuned, so the gap may narrow with tuning, but LightGBM needs no scaling or imputation and
   was the stronger model without tuning effort.
5. **More data helps only a little.** Refitting LightGBM on all 9.3M rows instead of 1M raises average
   precision from 0.8802 to 0.8828 and costs 5.4 times the training time (226 s against 42 s).
6. **What the model uses.** By share of total gain, the current bike count accounts for 58%, occupancy
   14%, the reading 5 minutes earlier 6%, the 1-hour mean 4%, the hour of day 4% and the station 4%. The
   model is mostly refining the current reading with the recent trend, the time of day and the station.

![LightGBM feature importance](images/m3/feature_importance.png)

**Decision.** The LightGBM model trained on all 9.3M rows is selected: it has the best validate average
precision (the selection metric), log loss and F1, it trains in under 4 minutes, and it predicts 1.26M readings in about 20 seconds (about 16
microseconds per reading), which is fast enough for the inference service in Milestone 4. It is
registered in MLflow as `dublinbikes-empty-t30` version 1 with alias `candidate`, with decision
threshold 0.414 (the F1-best threshold on validate).

**Test result** (April to June 2026, 1,521,858 readings, 10.11% empty at t+30). After the model and its
threshold were fixed, the test split was scored once by `src/10-evaluate.py`, which loads the model from
the MLflow registry. `results/test_scores.json` records the result, and the script refuses to score test
again while that file exists. The 95% intervals come from 200 bootstrap resamples of the 91 test days
(whole days are resampled, because readings on the same day are not independent).

| Model | Average precision (95% interval) | Log loss | F1 | Precision | Recall |
|---------------------|----------------------------|----------|----------|-----------|----------|
| LightGBM | **0.8659** (0.8608 to 0.8718) | **0.1035** | **0.7760** | 0.7726 | 0.7794 |
| Lookup baseline | 0.6908 (0.6826 to 0.6995) | 0.1333 | 0.7608 | 0.7630 | 0.7586 |
| "Empty now" baseline | 0.6032 (0.5937 to 0.6136) | 0.7777 | 0.7608 | 0.7630 | 0.7586 |

The thresholds are those chosen on validate (0.414 for LightGBM), not re-tuned on test.

- LightGBM's test average precision is 0.017 lower than on validate (0.8659 against 0.8828). Part of this is
  expected, because validate was used for early stopping and for choosing the model; the baselines also
  score lower on test (lookup 0.6908 against 0.7130), so part of it is the test period being harder.
- The gap over the lookup baseline holds: the 95% interval for the difference in average precision is
  0.170 to 0.180, which excludes zero. Following the rule set before scoring test (promote only if the
  interval for the difference excludes zero), version 1 was given the MLflow alias `champion`.
- At the fixed threshold, the F1 gain is again small (0.776 against 0.761), as on validate.

## 6. Compute architecture

All training ran on the CPU of a laptop: an Apple M2 with 8 cores (4 performance and 4 efficiency cores)
and 16 GB of memory. No GPU was used.

**Why a CPU is sufficient.**

- **The data fits in memory.** The training split is 1.9 GB as a pandas DataFrame, loaded once from
  Parquet in under 3 seconds. Peak memory of the timing script, which holds the whole training split,
  was 5.0 GB at 1M rows and 6.2 GB at 9.3M rows, well under 16 GB. There is no data-loading bottleneck
  of the kind the HPC lecture describes, because nothing is streamed during training.
- **The workloads are short.** The full LightGBM search (40 trials on 1M rows) took 1,630 seconds
  (27 minutes; median trial 35 seconds). The final model on all 9.3M rows took 226 seconds. Logistic
  regression fits took about 8 seconds and the MLP 22 seconds.
- **The models do not benefit from a GPU here.** scikit-learn's logistic regression and MLP run on CPU
  only. LightGBM has a GPU build, but this machine has no CUDA GPU, and with training under 4 minutes there
  is little to gain from the setup cost. A distributed or multi-GPU setup would add communication and
  cost with nothing to speed up.

**Measurements** (`src/09-c-compute.py`, `results/compute_timing.csv`). LightGBM with the chosen settings
and a fixed 300 rounds, so every run does the same work:

| Experiment | Setting | Fit time | Speed-up |
|----------------------------------|----------------------------|-------------------|-------------------|
| Threads (1M rows) | 1 thread | 21.7 s | 1.00× |
| | 2 threads | 13.2 s | 1.64× |
| | 4 threads | 9.4 s | 2.30× |
| | 8 threads | 11.1 s | 1.96× |
| Rows (8 threads) | 250,000 | 6.4 s | |
| | 1,000,000 | 10.9 s | |
| | 4,000,000 | 33.1 s | |
| | 9,330,011 | 56.8 s | |

![Training time against threads and rows](images/m3/compute_timing.png)

**Observations.**

1. **8 threads is slower than 4 on this machine.** Because this was unexpected, the 4- and 8-thread runs
   were repeated three more times: 4 threads took 9.1 to 9.6 seconds and 8 threads 11.0 to 12.0 seconds.
   The M2 has 4 performance and 4 efficiency cores; with 8 threads the performance cores likely wait for
   the slower efficiency cores at each synchronisation step. The training runs in this milestone used 8
   threads, so they would have taken about 15 to 20% less time with 4. Future runs should set 4 threads.
2. **Parallel speed-up is far from ideal.** Even at 4 threads the speed-up is 2.3×, not 4×. Each boosting
   round has serial parts (computing gradients, choosing the split), and threads must synchronise.
3. **Time grows more slowly than the data.** 9.3 times more rows took 5.2 times longer (56.8 s against
   10.9 s), because LightGBM bins each feature into histograms once and then works on the bins.
4. **Better use of the cores.** Since one training run cannot use all 8 cores well, the Optuna search
   could run two trials at a time with 4 threads each. This was not done, because 27 minutes was
   acceptable, but it is the obvious next step if the search grows.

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
./src/10-evaluate.py       # test score (once) and error analysis
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

## 8. Model card

The full card is `MODEL_CARD.md` in the repository. Short version:

| Field | Value |
|------------------------|------------------------------------------------------------------------|
| Model | `dublinbikes-empty-t30` version 1 (MLflow aliases `candidate` and `champion`): LightGBM, 1,201 rounds, threshold 0.414 |
| Task | Probability that a Dublin Bikes station has zero bikes 30 minutes after a reading |
| Intended users | Riders choosing a station; the operator planning where to move bikes. Academic project |
| Training data | data.gov.ie Dublin Bikes history (CC-BY 4.0); train 2 May 2024 to 31 December 2025, 9,330,011 readings, 115 stations; data version `e57992970881` |
| Features | 27: current reading, 9 lags, rolling means and standard deviations, calendar, station and location, occupancy, 30-minute change |
| Evaluation | Average precision (selection metric), log loss, ROC-AUC, F1; validate for choices, test scored once |
| Test result (April to June 2026) | Average precision 0.866 (95% interval 0.861 to 0.872), F1 0.776, precision 0.773, recall 0.779; lookup baseline 0.691 |
| Known limitations | Misses most stations about to become empty (recall 16%) and most refills; weaker at rush hour, at rarely-empty stations and after reporting gaps |
| Ethics | No personal data; show the probability rather than a yes or no; lower recall at rarely-empty stations could bias rebalancing |
| Version | Code commit `b2e3ae4`, trained 3 December 2026 on an Apple M2 CPU in 226 seconds |

## 9. Error analysis and model weaknesses

The analysis uses the validate predictions of the selected model at its threshold of 0.414
(`src/10-evaluate.py`; tables in `results/error_*.csv`). It uses validate rather than test, so that what is
learned here can guide the next iteration without having looked at the test errors.

**1. The model fails when a station changes state.** Each validate reading falls into one of four cases,
depending on whether the station is empty now and whether it is empty 30 minutes later:

| What happens in the next 30 minutes | Readings | Wrong predictions | Share wrong |
|------------------------|------------|------------|----------|
| Stays empty | 88,148 | 2,804 | 3.2% |
| Becomes empty | 24,753 | 20,763 | 83.9% |
| Is refilled (empty now, not empty later) | 24,186 | 18,216 | 75.3% |
| Stays non-empty | 1,123,153 | 4,451 | 0.4% |

The two changes of state account for 38,979 of the 46,234 wrong predictions (84%). The model catches only
16% of stations that are about to become empty, and for 75% of empty stations that are about to be
refilled it predicts they will stay empty. In effect the model has learned an improved version of "the
station will stay as it is", which matches the feature importance in section 5 (the current bike count
carries 58% of the gain). Refills are especially hard: many are probably the operator moving bikes by
van, which nothing in the data records.

**2. Errors peak at commuting times.** On weekdays, recall is 0.993 on average between midnight and
04:00, but falls to 0.556 at 07:00 and to its lowest, 0.548, at 16:00. At weekends the lowest recall is
0.670, also at 16:00. Rush hours are when stations empty and fill fastest, so they are when the "stays as
it is" pattern breaks most often.

![Errors by hour of day and by what happens in the next 30 minutes](images/m3/error_hour_transition.png)

**3. Few bikes left is the hardest situation.** Of the 147,557 readings with 1 or 2 bikes, 13.4% are empty
30 minutes later, and the model catches only 17% of them (recall 0.170). These are the readings a rider
cares about most.

**4. Confidently wrong predictions.** 895 readings were given a probability of at least 0.9 but the
station was not empty 30 minutes later; every one of them was empty at the time of the prediction, so
all are refills. 4,689 readings were given a probability of at most 0.1 but the station did become empty;
they had a median of 3 bikes at the time, and the most common hours were 08:00 (412), 17:00 (405) and
16:00 (336).

**5. Station differences.** The stations most often empty, which the Milestone 2 EDA highlighted, are
predicted well: station 61 (40.1% of readings empty) has recall 0.91 and station 79 (35.4%) has 0.94,
because a station that stays empty is easy to predict. The highest error rates are at stations 111, 2, 6,
39 and 15 (10% to 14% of readings wrong), which are empty 13% to 19% of the time and change state often.
Station 39 has the lowest recall of these (0.37). At the other end, 26 of the 114 stations have recall
below 0.5; they are rarely empty (median 2.9% of readings), so the model seldom predicts empty there.

**6. Missing readings.** 15,842 validate readings (1.3%) lack at least one of the lags from 5 to 60
minutes, because the station did not report in that window. Average precision on these is 0.786 against
0.883 on the rest, so the model is less reliable straight after a reporting gap.

**7. The probabilities are well calibrated.** In ten probability bands, the observed share of empty
stations is within 0.03 of the mean predicted probability. Between 0.5 and 0.9 the model slightly
under-predicts (for example, 0.851 predicted against 0.877 observed). The probabilities can therefore be
shown to users directly, for example "70% chance this station is empty in 30 minutes".

![Recall by station, and calibration](images/m3/error_station_calibration.png)

**Possible improvements**, in the order I would try them:

1. Add features that describe the rate of change: bikes taken and returned in the last 5, 10 and 15
   minutes, and the time since the station was last empty or full. These target the "becomes empty" errors.
2. Add the state of neighbouring stations, since riders who find one station empty move to the next.
3. Add weather (rain reduces cycling) and, if available, the operator's rebalancing records, which would
   explain refills.
4. Use different thresholds by time of day, since the cost of a missed empty station is highest at rush
   hour.
5. Model the bike count (the regression target from Milestone 2), so the service can show "about 2 bikes"
   rather than only "empty or not".

## 10. Use of generative AI

**Tool:** Claude Code (Anthropic), using the Claude Opus 5.5 model.

**What it was used for:**

- Reading the course material and two example Milestone 3 reports, and mapping the rubric onto this
  project.
- Writing the code for this milestone: `src/09-a-fetch.py`, `src/09-b-train.py`, `src/09-c-compute.py`,
  `src/10-evaluate.py`, `src/model_lib.py`, `src/make-report.sh` and `config/train.yaml`.
- Running the scripts, reading their logs, and drafting the text of this report, `MODEL_CARD.md` and the
  README changes, including the tables and plots.
- Fixing the setup problems found along the way (the missing `.gitignore`, LightGBM's OpenMP dependency,
  the two errors in MILESTONE2.md).

**How the output was checked:**

- The lag features were checked for leakage before the results were trusted: every lag window in
  `src/04-features.py` ends before the current reading, and only the target looks forward.
- Every number in this report was compared with the script logs, the files in `results/` or the MLflow
  store. Several draft errors were found and corrected this way (a feature count, a run count, a
  precision-recall figure read from a plot, and one unsupported claim, which was removed).
- The unexpected result that 8 threads is slower than 4 was repeated three times before being reported.
- The test split was scored once, by a script that refuses to score it again.

I decided the scope and order of the work, and I am responsible for the submitted code, results and
report.
