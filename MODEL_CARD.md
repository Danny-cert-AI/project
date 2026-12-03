# Model card: dublinbikes-empty-t30

## Model details

| Field | Value |
|---|---|
| Name and version | `dublinbikes-empty-t30` version 1 in the MLflow model registry (aliases `candidate` and `champion`) |
| Type | LightGBM gradient-boosted decision trees, binary classification |
| Settings | learning rate 0.0216, 138 leaves, 247 minimum rows per leaf, feature fraction 0.67, bagging fraction 0.71, L2 penalty 0.59, 1,201 boosting rounds (early stopping on validate) |
| Decision threshold | 0.414, the threshold with the best F1 on validate |
| Code | `src/09-b-train.py` and `src/model_lib.py`, commit `b2e3ae4`; settings in `config/train.yaml` |
| Training data version | `e57992970881` (SHA256 prefix of `datasets/processed.manifest.json`) |
| Environment | Python 3.14.10, LightGBM 4.7.0, scikit-learn 1.9.1, MLflow 3.18.0; all packages pinned in `requirements.lock` |
| Trained on | Apple M2 CPU (8 cores, 16 GB), 226 seconds, no GPU |
| Date | 3 December 2026 |

## Intended use

- **Task:** for one Dublin Bikes station at one reading, the probability that the station will have
  zero bikes 30 minutes later.
- **Intended users:** riders deciding whether to walk to a station, and the operator deciding which
  stations need bikes moved before they run out.
- **Intended setting:** an academic project (SETU, Data Handling and Infrastructure for AI). In
  Milestone 4 the model will be served by an inference API.
- **Not intended for:** guarantees to individual riders, or any decision with financial or safety
  consequences without a person checking it. The model predicts only "empty or not"; it does not
  predict the number of bikes or free docks.

## Training data

- **Source:** the Dublin Bikes station-status history published on data.gov.ie
  (<https://data.gov.ie/dataset/dublinbikes-api>) under the Creative Commons Attribution 4.0 licence.
- **Processing:** the Milestone 1 and 2 pipeline (`src/01-a-download.py` to `src/07-store.py`):
  invalid rows removed (5.10% of raw rows), features built in BigQuery, split by date, stored as Parquet.
- **Train:** 2 May 2024 to 31 December 2025, 9,330,011 readings from 115 stations, 10.39% empty at t+30.
- **Validate:** January to March 2026, 1,260,240 readings, 8.96% empty. Used for early stopping, model
  choice and the threshold.
- **Test:** April to June 2026, 1,521,858 readings, 10.11% empty. Scored once, after the model and
  threshold were fixed.
- **Known gaps:** no readings on 39 days (27 in September 2024, 1 in July 2025, 11 from 25 January to
  4 February 2026).

## Features

27 inputs, all known at prediction time: the current bike and dock counts, capacity, location and
distance from the city centre; the bike count 5, 10, 15, 30, 60, 180, 360, 720 and 1,440 minutes earlier;
the 1-hour and 6-hour rolling mean and standard deviation; hour, day of week, weekend, month and Irish
public holiday; occupancy (bikes divided by capacity); the change in bikes over the last 30 minutes; and
the station as a category. The current bike count carries 58% of the model's total gain.

## Evaluation

| Split | Average precision (95% interval) | ROC-AUC | Log loss | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Validate | 0.8828 | 0.9849 | 0.0866 | 0.7944 | 0.7976 | 0.7913 |
| Test | 0.8659 (0.8608 to 0.8718) | 0.9808 | 0.1035 | 0.7760 | 0.7726 | 0.7794 |

The test intervals come from 200 bootstrap resamples of whole days. On test, the best baseline (the
probability of being empty given the current bike count, learned from train) has average precision
0.6908 (0.6826 to 0.6995) and F1 0.7608. Average precision is the selection metric because only about
one reading in ten is positive.

## Limitations

- **Changes of state.** On validate, the model catches only 16% of stations that are about to become
  empty, and predicts "still empty" for 75% of empty stations that are about to be refilled. These two
  cases cause 84% of its errors.
- **Rush hours.** Weekday recall falls from 0.993 overnight to 0.556 at 07:00 and 0.548 at 16:00.
- **Stations that are rarely empty.** 26 of the 114 stations have recall below 0.5.
- **Reporting gaps.** Readings that lack a recent lag score lower (validate average precision 0.786
  against 0.883).
- **Small F1 gain.** At its threshold the model improves F1 only slightly over "the station stays as it
  is" (validate 0.794 against 0.783); its main gain is in ranking stations by risk.
- **Time period.** Trained on May 2024 to December 2025. A change to the scheme (new stations, a new
  fleet, new pricing) would need retraining.

## Ethical considerations

The data contains no personal information: only counts of bikes and docks per station. Riders could be
inconvenienced if they rely on a wrong prediction, so the probability should be shown rather than a
yes or no. Recall is lower at stations that are rarely empty; if the operator used the model to plan
rebalancing, those stations would get less attention, so its use there should be checked.

## How to load it

The MLflow store (`mlflow.db`) is local and not committed; running `src/09-b-train.py` recreates it.

```python
import mlflow
import mlflow.lightgbm

mlflow.set_tracking_uri("sqlite:///mlflow.db")
booster = mlflow.lightgbm.load_model("models:/dublinbikes-empty-t30@champion")
# features built as in src/model_lib.py (load_split, FEATURES)
probability_empty = booster.predict(features)
will_be_empty = probability_empty >= 0.414
```
