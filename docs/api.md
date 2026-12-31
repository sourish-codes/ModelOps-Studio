# API guide

The running OpenAPI contract is authoritative (`/docs` and
`/openapi.json` when enabled). The examples below describe the initial
control-plane routes and use fabricated placeholders for IDs/tokens only, not
fabricated operational results. Do not paste real tokens into shell history or
screenshots.

## Authentication and status

Access is local. Role tokens for admin, engineer, reviewer, viewer and
predictor are generated in the runtime directory's `local-access.json`.
The browser uses the launcher's authorized login or an entered token. API
clients use `Authorization: Bearer <token>`.

```text
GET /health
GET /ready
GET /metrics
GET /v1/system/info
GET /v1/system/resources
GET /v1/state
Authorization: Bearer <role-token>
```

The public health response is minimal; `/ready` reports invalid restored
active releases and `/metrics` exposes an authenticated Prometheus-format
retained-prediction-events gauge. The current app rate-limits `/v1/` calls
by client IP to 600 per minute; keep benchmark and UI polling rates inside
the stated boundary, and report HTTP 429 rather than discarding it. Workspace state includes persisted
datasets, jobs, models, deployments, alerts, audit, drift reports,
retraining, active version, monitoring and actor information permitted by
the role. A live health check is not proof of a ready deployed model.

## Dataset operations

- `GET /v1/datasets`: list dataset versions.
- `GET /v1/datasets/{id}`: bounded inspection of an exact version.
- `GET /v1/datasets/{dataset_id}/versions`: logical dataset versions.
- `POST /v1/datasets/{id}/validate`: inspect and verify current bytes.
- `POST /v1/datasets`: multipart file, name, target, problem, and optional
  logical dataset ID where permitted.
- `POST /v1/datasets/synthetic`: generate a labeled synthetic fixture.

```json
{"problem":"classification","seed":42,"rows":1500}
```

Retain the returned **version** ID, not merely the logical dataset name. New
version requests must not overwrite old content. File/path access is managed
by server metadata.

## Training

```text
POST /v1/training/jobs
GET /v1/training/jobs
GET /v1/training/jobs/{id}
GET /v1/training/jobs/{id}/logs
POST /v1/training/jobs/{id}/cancel
```

Example candidate configuration (replace version placeholder):

```json
{
  "dataset_id":"<dataset-version-id>",
  "model_name":"transaction-risk",
  "algorithm":"logistic_regression",
  "seed":42,
  "validation_fraction":0.2,
  "test_fraction":0.2,
  "split":"stratified"
}
```

Only use supported algorithm/configuration combinations. Observe returned job
status and real logs until completion/failure. A job ID is not a model ID.

## Experiments and evaluation

```text
GET /v1/experiments
POST /v1/experiments/compare
GET /v1/models
GET /v1/models/{id}
GET /v1/models/{id}/versions
POST /v1/models/{id}/evaluate
POST /v1/models/{id}/approve
POST /v1/models/{id}/reject
```

```json
{"model_ids":["<candidate-a-id>","<candidate-b-id>"]}
```

Review the exact gate contract; classification and regression metrics must be
appropriate to the task. Illustrative eligibility policy:

```json
{"policy":{"min_f1":0.60,"max_latency_ms":100.0,"max_artifact_bytes":10000000}}
```

A reviewer/admin decision:

```json
{"reason":"Synthetic evaluation meets this version's approved policy."}
```

The example thresholds are not universally valid. Evaluate using actual
metrics and approval policy before releasing.

## Releases and predictions

```text
GET /v1/deployments
GET /v1/deployments/{id}
POST /v1/deployments
POST /v1/deployments/rollback
POST /v1/predict
POST /v1/feedback
```

Release or rollback references an exact model ID and reason:

```json
{"model_id":"<approved-model-id>","reason":"Controlled local demonstration"}
```

The prediction feature object follows the exact deployed schema; a possible
synthetic transaction input looks like:

```json
{
  "features":{
    "amount":125.5,
    "frequency":3,
    "region":"north",
    "merchant_risk":0.2,
    "device_age_days":90
  }
}
```

Read the actual model feature schema and categorical vocabulary before using
the example. A successful result has a real prediction, model version, request
ID and latency. For an explicitly known outcome only:

```json
{"prediction_id":"<prediction-id>","outcome":0}
```

## Monitoring, drift and retraining

```text
GET /v1/monitoring/overview
GET /v1/monitoring/performance
GET /v1/monitoring/resources
POST /v1/drift/check
GET /v1/drift/reports
GET /v1/drift/reports/{id}
GET /v1/alerts
POST /v1/alerts/{id}/acknowledge
POST /v1/alerts/{id}/resolve
POST /v1/retraining/jobs
GET /v1/retraining/jobs
POST /v1/retraining/schedules
GET /v1/retraining/schedules
DELETE /v1/retraining/schedules/{id}
GET /v1/approvals
GET /v1/audit
```

```json
{"model_id":"<model-id>","window_minutes":60}
```

A drift report with too few observations is explicitly insufficient data.
Use a verified labeled dataset version for controlled retraining:

```json
{"dataset_id":"<new-labeled-dataset-version-id>","model_id":"<model-id>","reason":"Reviewed labeled dataset"}
```

Monitor the resulting training job; retraining never bypasses quality gate
and approval. To register a local administrator-managed schedule include the
model ID, dataset version, `interval_minutes`, reason and optional
`enabled` (15–43,200 interval minutes). Disabling via DELETE marks it
disabled; it does not erase the prior training/audit history.

## Error semantics

Use HTTP status and structured response details rather than parsing UI text.
Invalid shapes/types/configurations should return a validation/client error;
unauthenticated and unauthorized requests are distinct; unavailable IDs and
disallowed state transitions must not create records. Queue limits,
incompatible inputs, corrupted artifacts and insufficient monitoring data
have explicit error/status semantics. Exact status codes and validation
details are documented by the running API and corresponding tests.
