# Training engine and worker

## Configuration

A job references an immutable dataset version, compatible model algorithm,
feature list, problem type, seed, split strategy, validation/test fractions and
allowlisted hyperparameters. Do not accept arbitrary import paths, Python
expressions or uploaded training code. The training subprocess uses the same
trusted application code and bounded resources.

Initial classification choices include logistic regression, decision tree,
random forest and gradient boosting; regression uses linear/ridge,
random-forest regression and gradient-boosting regression. Any algorithms not
valid for a dataset problem must be rejected. Scope is conventional tabular
CPU training, not GPU/distributed training or automatic tuning.

## Split semantics

Use deterministic, recorded seeds. Stratification for suitable classification
data preserves class distributions; a chronological split holds later demand
observations out in forecasting-style workflows. Fit encoders, imputers and
scalers on the training partition only. Store the fitted preprocessing/model
pipeline together. Validation metrics guide selection; reserve held-out test
results for final quality evidence and never tune repeatedly against them.

## Job state machine

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> validating
    validating --> preprocessing
    preprocessing --> training
    training --> evaluating
    evaluating --> saving
    saving --> completed
    queued --> cancelled
    training --> cancelling
    cancelling --> cancelled
    validating --> failed
    preprocessing --> failed
    training --> failed
    evaluating --> failed
    saving --> failed
    training --> interrupted
```

An implementation can omit intermediate states for a particular algorithm if
it records actual progress honestly; do not generate decorative progress
without state transitions. Durable job metadata includes timestamps,
configuration, logs, terminal status, error reason and candidate model
relationship. The current queue limit is 12 nonterminal jobs with one active child; the
API supports a bounded timeout between 10 and 900 seconds. A bounded
supervisor must claim/execute only permitted work,
enforce timeout and cancellation, and recover stale jobs without silently
publishing partial artifacts. Killing all Python processes is not a safe
cancellation strategy; target the specific isolated child.

## Reproducibility

Record dataset hash, split/configuration, software dependency versions,
framework, seed, algorithm, evaluation and model artifact hash. Reproducible
numerical results require matching versions and tolerance, even with a seeded
run; platform BLAS and threading may affect last-bit results. MLflow preserves
actual experiment metadata. A job with failed tracking or artifact creation
must not be misreported as a verified completed run.

Measure training duration and memory under comparable CPU configuration.
Never compare unrelated algorithm/dataset workloads as speedup evidence.
