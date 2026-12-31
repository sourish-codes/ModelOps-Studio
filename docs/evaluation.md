# Evaluation

A candidate is not good solely because fitting succeeded. Evaluate task-
appropriate metrics on identified splits and record counts and efficiency
measurements. Preserve exact dataset, seed and model version linkage.

## Classification

- Accuracy is the fraction of correct predictions, but can obscure rare classes.
- Precision measures correct positives / predicted positives.
- Recall measures correct positives / actual positives.
- F1 is the harmonic mean of precision and recall. Report undefined metrics
  explicitly rather than invent numbers.
- ROC/AUC and PR/AUC summarize score ranking across thresholds when the data
  and estimator permit them. Rare-event tasks need attention to PR-AUC.
- A confusion matrix and per-class counts make tradeoffs interpretable.

A majority baseline is a useful comparison but not a deployment threshold.

## Regression

MAE is a mean absolute error in target units; MSE and RMSE penalize larger
errors, with RMSE restoring target units; R² measures relative explained
variation and can be negative. Inspect residuals and compare to a simple
baseline on the same split. A chronology-aware demand model should not leak
future data.

## Efficiency

Record model file size, fitting time and real inference measurement parameters.
An inference latency sampled during evaluation is not end-to-end HTTP latency;
a benchmark must explicitly identify its measurement boundary.

## Split integrity

Separate validation and final held-out evaluation. Quality policy references
the exact metric set and split used. Don't select among candidates by
repeatedly consulting held-out scores. A pass on synthetic data demonstrates
the engineering workflow, not real-world suitability.
