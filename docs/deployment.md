# Deployment controller and prediction

A release is a mutable active pointer to an immutable registry artifact.
It can be changed only through an authorized, recorded operation, following
candidate quality eligibility and reviewer approval.

## Atomic operation

1. Resolve exact candidate and approval state.
2. Check path, checksum, feature schema and artifact provenance.
3. Initialize/warm a new trusted runtime; execute representative validation
   prediction and health check.
4. Serialize the release decision with the local lock/transaction.
5. Persist the new active reference and record outcome; switch the runtime
   handle only after successful checks.
6. In-flight requests retain their captured previous version. If preparation
   fails, do not replace the old healthy handle.

A single API process is the supported design. Adding Uvicorn workers without
cross-process coordination may lead to stale in-memory handles. Do not claim
high availability or distributed consensus from a process-local lock.

## Prediction requests

Supply a typed feature object matching the exact active model. Reject missing,
unknown or invalid type/range fields with structured errors. A result includes
a request ID, real output, applicable score/confidence, latency and exact model
version, plus enough telemetry linkage for delayed feedback.

A classification probability is not automatically calibrated confidence.
Regression outputs need not be probabilities. Do not collect unknown
features or arbitrary data silently.

A successful health response proves the process is reachable, not that every
model is approved, that an active model is loaded or all dependencies are
performing within a particular SLA. Inspect release readiness/status and make
a version-tagged prediction to establish usability.
