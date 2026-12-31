# ModelOps Studio

**From experiment to reliable intelligence.**

A local-first machine learning lifecycle management platform. Move from
versioned data to reproducible training, evaluation, approval, deployment,
prediction, monitoring, drift review and controlled retraining in one
auditable workspace.

**Status:** functional, verified local CPU-first implementation. Windows and clean-cloud tests, real browser workflows and hardened non-root Docker smoke passed. Final approved interface served at localhost:8009; see the verification report for measured results and remaining limitations. Nothing has been published to
GitHub. Counts and live telemetry come from the real backend. The Overview and
Monitoring charts offer a separately labeled illustrative trend when fewer than
three time buckets have recorded traffic. Example values are never used as
metrics or stored. The separate Phase 0 visual prototype is illustrative.
Do not interpret this README as proof that every test, benchmark or optional
extension passed. See [verification](docs/verification.md).

## What this project demonstrates

Scikit-learn and MLflow deliver ML primitives and experiment tracking.
ModelOps Studio develops the surrounding control-plane engineering:

- immutable, hash-addressed dataset versions, validation and provenance;
- bounded, persistent job orchestration and isolated model fitting;
- evaluation evidence with validation/test splits, threshold-based quality
  decisions and a registry linked to training inputs;
- reviewer approval, trusted artifact loading, version-aware deployment,
  failed promotion preservation and rollback;
- actual predictions, delayed outcome feedback, latency/error telemetry,
  statistical drift checks and deduplicated operational review;
- controlled retraining and observable audit history;
- typed APIs, meaningful role restrictions and a responsive workspace.

### Complementary, not duplicated

| Existing project | Responsibility | ModelOps Studio adds |
|---|---|---|
| InferenceX | CPU/GPU inference optimization | Training-to-release control; no replacement inference scheduler |
| CloudForge | Container and resource infrastructure | ML release governance, not another container platform |
| VisionEdge AI | Vision-specific ML applications | General lifecycle management |
| NeuroSearch | Information retrieval | Dataset/model lineage and ML release evidence |
| Quorix | Distributed consensus | Local approval and audit, not another blockchain |
| RentFit | Transactional marketplace | MLOps-specific orchestration and monitoring |

## Architecture

![ModelOps Studio system architecture](docs/architecture.svg)

```mermaid
flowchart LR
    UI[React workspace] --> API[FastAPI control plane]
    API --> DB[(SQLite metadata)]
    API --> DS[Bounded dataset ingest]
    DS --> FS[(Private artifact files)]
    API --> J[Persistent job queue]
    J --> W[Isolated CPU training]
    W --> ML[scikit-learn]
    W --> T[(MLflow tracking)]
    ML --> R[Evaluation and gates]
    R --> MR[Immutable model registry]
    MR --> AP[Reviewer approval]
    AP --> D[Release controller]
    D --> P[Version-aware predictor]
    D --> FS
    P --> M[Telemetry and feedback]
    M --> DR[Statistical drift]
    DR --> A[Alerts and retraining review]
    A --> J
    API --> AU[Audit records]
    AU --> DB
```

The repository is intentionally a modular monolith and bounded local worker,
rather than a microservice fleet. See the
[architecture](docs/architecture.md) and [trade-offs](docs/tradeoffs.md).

## Technology

Python 3.12 is the reference environment for the container and CI; choose a
compatible, separately tested Python interpreter for Windows. FastAPI,
Pydantic, Uvicorn, SQLite, NumPy, pandas, scikit-learn, SciPy, MLflow and
joblib (trusted internally generated artifacts only). The UI uses
React, TypeScript, Vite, HTML and CSS. Docker Compose packages the local
application; no Kubernetes, cloud credentials or paid API are required.

## Quick start

Use a **new** virtual environment. Do not modify other projects' environments.
Node 24 is the reference frontend toolchain. Dependency compatibility and
installation are measured during verification, not inferred from a Python
version number.

### Windows PowerShell

```powershell
# From the ModelOps-Studio directory
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe -m modelops.launch --port 8009 --open-browser
```

If this interpreter is not installed, select one that is present and has
compatible dependency wheels. Do not replace the system Python. The Windows
project setup may use a compatible isolated environment created during the
actual build; use that environment instead of creating another.

### Linux/macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
(cd frontend && npm ci && npm run build)
.venv/bin/python -m modelops.launch --port 8009
```

Open <http://127.0.0.1:8009/>. The whole system is local;
<http://127.0.0.1:8009/docs> provides OpenAPI documentation if enabled by the
running application. Runtime data and local role tokens are initialized
separately from code on first startup. The local-access file is
`<data>/local-access.json`; it contains generated tokens for admin, engineer,
reviewer, viewer and predictor. Treat these as credentials and do not share
them in screenshots, logs or examples. `--open-browser` starts the authorized
local admin interface without copying a secret into source; the client removes
the initialization fragment from its location. Other roles enter their scoped
token in the sign-in view.

### Docker (optional)

```bash
docker compose up --build
curl --fail http://127.0.0.1:8009/health
docker compose down
```

Docker Desktop/daemon must already be running. This configuration stores
runtime data in the named `modelops-data` volume, runs as a non-root user and
publishes only to host loopback. Do not add `-v` to the down command unless
you intentionally want to remove all container runtime data. See
[DevOps and recovery](docs/devops.md).

## Workflow

1. **Datasets:** generate the synthetic transaction-risk classification
   fixture or demand regression fixture, or ingest a bounded labeled file.
   Inspect schema, quality and the immutable version ID.
2. **Training Lab:** select that exact dataset version, algorithm, seed and
   validated feature/hyperparameter configuration. Start a genuine training
   job, wait for status and recorded evaluation.
3. **Experiments / Evaluation Lab:** compare recorded runs, examine held-out
   metrics and apply configurable quality gates. Thresholds are workload
   choices, not universal model quality targets.
4. **Registry / Governance:** review lineage, integrity and gate evidence.
   Approve or reject an exact candidate using an authorized role.
5. **Deployments:** deploy an approved candidate with a reason; inspect the
   active model/version. Invalid candidates cannot silently replace it.
6. **Prediction Playground:** enter inputs matching the deployed feature
   schema and inspect the actual version-tagged result. Submit outcome
   feedback only when a real/synthetic controlled label is known.
7. **Monitoring / Drift Lab:** inspect measured windows and feature tests.
   Charts use real bounded request buckets in Live mode; the explicit Example
   mode demonstrates the graph without altering recorded telemetry.
   Drift is not evidence of a causal change or measured accuracy loss.
8. **Pipelines:** request controlled retraining using a verified labeled
   dataset version. New candidates pass the same gates and approval flow.
9. **Roll back:** select an eligible prior version and record the reason.
   Confirm the version through a fresh prediction.

The synthetic financial example is not a real fraud detection model.
The synthetic demand example demonstrates regression and chronological split,
not independently validated demand forecasting effectiveness.

## API map

All application operations use explicit dataset/model version IDs and
bearer role tokens. The OpenAPI schema of the actual running service is
authoritative. The local `/health` endpoint is suitable for liveness checks;
a health response alone does not establish a deployed model's readiness.

| Domain | Route families |
|---|---|
| Datasets | `/v1/datasets`, `/v1/datasets/synthetic` |
| Jobs | `/v1/training/jobs` |
| Tracking | `/v1/experiments` |
| Registry/evaluation | `/v1/models` |
| Deployment | `/v1/deployments` |
| Predictions/outcomes | `/v1/predict`, `/v1/feedback` |
| Monitoring | `/v1/monitoring`, `/v1/drift/check`, `/v1/alerts` |
| Governance/retraining | `/v1/retraining/jobs`, `/v1/audit` |
| Workspace status | `/v1/state`, `/v1/system/info` |

See [API guide](docs/api.md) for example requests and error semantics.

## Tests and engineering evidence

```bash
python -m pip install pytest pytest-cov ruff
python -m pytest -q --cov=modelops --cov-report=term-missing
python -m ruff check --select E9,F63,F7,F82 modelops tests
python -m ruff format --check modelops tests
(cd frontend && npm ci && npm run build)
```

Use the actual isolated virtual environment's Python on Windows. Configured
CI checks backend tests and coverage, frontend build, dependency audits and
a Docker smoke check. Formatting is reported as advisory during integration
and should become a required check once all modules are formatted. It has not run on GitHub, since publication is not
authorized.

- [Benchmark method](docs/benchmarking.md)
- [Verification tracker and measured results](docs/verification.md)
- [Security considerations](SECURITY.md)
- [Known limitations and future roadmap](docs/tradeoffs.md)

### Measured final-source CPU benchmark

The [reproducible clean-environment benchmark](benchmarks/README.md) ran three
actual tracked Random Forest jobs on the same synthetic transaction-risk
dataset, with identical held-out indices and results.

| Evidence | Measured value |
|---|---:|
| Held-out accuracy / F1 | 91.0% / 0.76923 |
| ROC-AUC / PR-AUC | 0.95171 / 0.84898 |
| MLflow runs | 3/3 completed |
| Median actual fit | 0.2518 s |
| Predictions including concurrent rollback | 341/341 successful |
| Median HTTP trial throughput | 7.689 requests/s |
| Median HTTP trial P95 | 1,281.69 ms |
| External rollback duration | 0.838 s |
| Concurrent rollback requests | 40/40 successful |

Measurements are from the stated shared-cloud CPU, in-process ASGI HTTP
workload, not a Windows GPU or cloud service performance claim. The synthetic
dataset does not establish real-world fraud efficacy. Both intentional shifts
were flagged; one repeated null sample produced a merchant-risk PSI warning.
Cold job startup and previous slower rollback results are preserved in the
reports. A passed test is not a production security certification.

## Screenshots

Actual browser captures from isolated synthetic test workspaces. The homepage and both current charts use the latest approved design. The
chart screenshots contain an isolated approved fixture model and ten actual
prediction requests, with deterministic timestamps for separated test buckets.
Historical deployment evidence uses an earlier palette. No access token or personal dataset appears in these images.

![ModelOps Studio homepage](docs/screenshots/home.png)

![Workspace with an isolated approved model and measured test requests](docs/screenshots/overview.png)

[Deployment workspace](docs/screenshots/deployments.png) | [Monitoring workspace](docs/screenshots/monitoring.png). These are not production customer records.

## Technical documentation

- [Architecture](docs/architecture.md)
- [Datasets](docs/datasets.md)
- [Training](docs/training-engine.md)
- [Experiment tracking](docs/experiment-tracking.md)
- [Evaluation](docs/evaluation.md)
- [Quality gates](docs/quality-gates.md)
- [Model registry](docs/model-registry.md)
- [Deployment](docs/deployment.md)
- [Rollback](docs/rollback.md)
- [Monitoring](docs/monitoring.md)
- [Drift detection](docs/drift-detection.md)
- [Retraining](docs/retraining.md)
- [Governance](docs/governance.md)
- [DevOps](docs/devops.md)
- [Security engineering](docs/security.md)
- [Interview guide (60 questions)](docs/interview-guide.md)

## License and author

ModelOps Studio · Built by **Sourish Saha** · MIT.

The license describes the source rights. It does not authorize publication,
deployment or sharing of this working copy or private runtime data.
