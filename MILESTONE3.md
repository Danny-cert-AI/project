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

*To be completed in step 2.*

## 3. Hyperparameter optimisation

*To be completed in step 2.*

## 4. MLOps and experiment tracking

*To be completed in step 2.*

## 5. Analysis and conclusions

*To be completed in step 2.*

## 6. Compute architecture

*To be completed in step 2.*

## 7. Reproducibility

*To be completed in step 2.*

## 8. Model card

*To be completed in step 4.*

## 9. Error analysis and model weaknesses

*To be completed in step 3.*

## 10. Use of generative AI

*To be completed in step 4.*
