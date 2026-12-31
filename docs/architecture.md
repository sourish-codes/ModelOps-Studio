# Architecture

ModelOps Studio is a local control plane over model lifecycle state. It is not
a replacement for MLflow, TensorFlow, Kubernetes, a cloud deployment control
plane or InferenceX's optimized prediction scheduler.

## Component boundaries

| Component | Responsibility | Not responsible for |
|---|---|---|
| React/TypeScript workspace | Typed requests, views, real state refresh, loading and error states | Training, authorization or direct database writes |
| FastAPI | API, input boundaries, role authorization, orchestration | Statistical model fitting in request handler |
| SQLite Store | Durable metadata, transactions, audit records | Raw model math, tracking internals |
| Datasets | Bounded ingestion, schema, immutable version, validation, integrity | Arbitrary code extraction or external URLs |
| TrainingService | Durable queue, state transitions, worker supervision | Unbounded parallelism |
| Scikit-learn | Preprocessing and estimator fitting/reproducible inference | Approval, deployment or governance |
| MLflow | Actual run/parameter/metric/artifact tracking | App-wide control-plane permissions |
| Evaluation and gates | Recorded metrics, contextual policy checks | Approving its own candidate |
| ReleaseService | Artifact integrity, warm-up, active handle, atomic promotion and rollback | Advanced dynamic batching |
| Monitoring and drift | Bounded observations, feedback, drift reports, alerts | Causal proof or fabricated labels |
| Retraining and governance | Deliberate labeled retraining/review and auditable transitions | Automatically promoting on drift |

Use the implementation modules to trace each component. Runtime directories
are outside the frontend source and are only accessed through validated
server-side identifiers.

## State and data flow

```mermaid
flowchart TD
    F[Bounded CSV/Parquet upload or synthetic generator] --> I[Validate / hash / version]
    I --> V[Immutable dataset record and bytes]
    V --> Q[Durable job + exact config]
    Q --> W[Training subprocess]
    W --> E[Train-only preprocessing and held-out evaluation]
    E --> T[MLflow run / integrity-checked model]
    T --> G{Quality gate}
    G -- fail --> B[Block promotion]
    G -- eligible --> R[Reviewer decision]
    R -- reject --> B
    R -- approve --> D[Warm candidate]
    D --> H{Release checks}
    H -- fail --> K[Keep prior release]
    H -- pass --> P[Atomically select active release]
    P --> PR[Predict: captured model version]
    PR --> M[Telemetry / labeled feedback]
    M --> S[Reference distribution comparison]
    S --> ALERT[Alert / review]
    ALERT --> Q
    P --> RB[Explicit rollback]
    RB --> D
```

### Control flow vs data flow

The browser invokes authorized API operations. The API writes durable state,
notifies the bounded worker, and responds with a stable ID; status queries are
independent of model fitting. The training process reads its dataset by exact
version, writes its own artifact and metrics, and registers a model only after
it has completed. The metadata database retains lifecycle ownership while
MLflow stores experiment details. Deployment is a separately authorized state
mutation. Prediction captures the selected in-memory handle, so activation of
a subsequent release must not change the version already in use by a request.

### Persistence design

SQLite is appropriate for a local single control-plane process. WAL, busy
timeouts and short transactions reduce conflicts. JSON metadata records keyed
by collection and stable IDs can support independently evolving schema; the
application, not SQL string interpolation from input, defines the allowed
collections and invariants. Large dataset and model content belongs in private
artifact files, referenced by stable record IDs and checksums. MLflow's own
store is separate, avoiding duplication of full tracking internals.

### Failure boundaries

- Invalid content: reject before committing the version.
- Corrupted dataset: reject training or reading rather than silently use it.
- Queue overload: return a clear bounded-capacity error.
- Timeout/cancel: stop the specific worker process and persist terminal state.
- Interrupted jobs: distinguish them from successful completed artifacts.
- Tracking or artifact failure: do not pretend a completed registered run.
- Missing/corrupted model or failed candidate warm-up: keep the healthy active
  release; fail closed on untrusted data.
- Concurrent activation: serialize the decision; old in-flight handles remain
  version-tagged.
- Unlabeled monitoring or insufficient samples: report uncertainty; no
  automatic model replacement.
- Process restart: recover durable metadata and reconstruct only a valid
  committed active handle.

These are design guarantees to be supported by tests; see
[verification](verification.md) for measured evidence and missing checks.

### Scaling path

A multi-process API with independently cached active handles would need a
shared generation protocol and consistent view of release state. A shared
SQL server, distributed queue and artifact object store become useful only
after concurrency and deployment requirements justify their operational cost.
The local scope deliberately does not promise these.
