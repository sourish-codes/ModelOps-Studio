# Experiment tracking

MLflow is an actual dependency of the training workflow, not a UI label.
It records runs with parameters, seeds, dataset/version references, measured
metrics and artifact references. Lifecycle metadata ties the job and registry
candidate to the exact MLflow run. MLflow's internal database remains separate
from the application's SQLite records.

The Experiments screen reads recorded run evidence; filtering and comparison
must use data from the running backend, not static values copied from a
prototype. Distinguish validation and held-out metrics by their names and split.
Comparisons should use the same dataset/split and task to establish a fair
baseline. Failed/cancelled/interrupted runs are not successful candidates.

An interruption can leave tracking state incomplete. Reconcile the model/job
record against tracking references before claiming resumability. Keep local
tracking DB/artifact directories out of source control. No external MLflow
tracking server is required. If local MLflow dependencies cannot initialize,
fail clearly and preserve the existing release rather than substitute invented
run IDs or metrics.

Verification checks real run creation, stored parameters and metrics, artifact
relationship and persistence after restart; record actual results in
[verification](verification.md).
