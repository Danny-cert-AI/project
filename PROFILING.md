---
title: "Profiling the Milestone 3 model"
subtitle: "Sprint 3 bonus — Dublin Bikes station availability prediction"
---

**Model:** the LightGBM classifier chosen in Milestone 3 (`dublinbikes-empty-t30` version 1 in MLflow,
1,201 trees, 27 features). Training was profiled with its settings for a fixed 300 rounds on all
9,330,011 training rows; inference with the registered model. **Machine:** Apple M2 laptop CPU (4
performance and 4 efficiency cores, 16 GB). **Tools:** cProfile with snakeviz, process memory sampled
every 0.1 s with psutil, and timed experiments (the PyTorch profiler does not apply to LightGBM). Code:
`src/11-profile.py`; results: `results/profiling/`.

## 1. Compute and memory: training inside LightGBM is the bottleneck

| Stage (9.3M rows) | Time | Process memory after |
|---------------------------------|----------|------------------------|
| Read Parquet | 0.3 s | 4.25 GB (0.87 GB at start) |
| Build features (pandas) | 0.8 s | 5.59 GB (peak) |
| LightGBM binning | 1.9 s | no increase |
| Training, 300 rounds, 4 threads | 56.1 s | – |
| Predict 1.26M rows (300 trees) | 3.9 s | – |

cProfile attributes 88.6% of the time to LightGBM's `Booster.update` (51.1 s: 300 calls of 0.17 s into
its C++ library), 6.1% to prediction, 3.0% to binning and 1.2% to pandas converting the DataFrame to
numpy. All other Python code takes under 0.1 s, so the cost is in native code that cProfile cannot see
into. **Memory** peaks at about 5.6 GB, almost all pandas (the 27 feature columns alone are
1,735 MB); LightGBM's binned data adds nothing measurable, and the registered model is 18.1 MB on disk
and loads in 0.54 s. macOS compresses idle memory, so only the peak figures are reliable.

![cProfile in snakeviz: lgb.train 54.1 s, of which Booster.update 51.1 s](images/profiling/snakeviz_cprofile.png){width=60%}

## 2. Inference latency (relevant to the Milestone 4 API)

| Rows per call | pandas input | numpy input | numpy, 1 thread |
|--------|---------|---------|---------|
| 1 | 0.64 ms | 0.058 ms | 0.052 ms |
| 100 | 2.68 ms | 1.96 ms | 9.21 ms |
| 10,000 | 183 ms | 174 ms | 935 ms |

For one row, converting a pandas DataFrame costs 11 times more than the prediction itself. For batches
of 100 or more, all cores give about 17 to 20 microseconds per row, against about 93 with one thread.

![Time per boosting round; prediction cost per row against batch size](images/profiling/rounds_latency.png){width=78%}

## 3. Mitigations, measured

Each change: 300 rounds on all rows, average precision on validate. The same baseline took 56.1 s and
50.9 s in one run, so differences under about 10% are noise.

| Change | Training | Binning | Input | Average precision |
|----------------------------------|---------|---------|---------|--------------|
| Baseline (4 threads, 255 bins, 138 leaves) | 50.9 s | 2.0 s | 1,735 MB | 0.8815 |
| 8 threads | 46.8 s | 2.1 s | 1,735 MB | 0.8815 |
| 63 bins | 54.8 s | 1.8 s | 1,735 MB | 0.8815 |
| 31 leaves | **40.9 s** | 1.6 s | 1,735 MB | 0.8770 |
| 10 most important features | 43.4 s | **0.6 s** | **650 MB** | 0.8784 |
| float32 input | 58.3 s | 2.2 s | 1,094 MB | 0.8815 |

31 leaves is the best speed-up (20% faster in two runs, losing 0.0045). The top 10 features cut input
memory by 63% and training by 15%, losing 0.0031. 63 bins halves the bin count but not the time: most
features are small counts, and the cost follows the rows. 8 threads was 8% faster here but 18% slower on
a 1M-row sample (Milestone 3), so on these mixed cores it depends on data size. float32 saves 37% of
input memory but no time.

## 4. Recommendations

**Training:** for the Milestone 4 retraining, use 31 leaves or the top 10 features if speed matters more
than the last 0.003 to 0.005 of average precision, and load only the feature columns, as float32.
**Inference service:** pass numpy arrays, not DataFrames; use one thread for single-row requests; batch
where possible; load the model once at start-up. **Not needed:** a GPU or distributed training; the data
fits in memory and training takes under a minute per 300 rounds.

*Reproduce:* `./src/11-profile.py --cprofile`, then `./src/11-profile.py` (about 10 minutes). *AI use:*
Claude Code wrote the profiling script and drafted this report; every figure was checked against
`results/profiling/`.
