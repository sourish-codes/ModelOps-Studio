# ModelOps Studio verification report

## GitHub Actions · 31 December 2026

[Run 1](https://github.com/sourish-codes/ModelOps-Studio/actions/runs/52969817399)
tested commit `62298e2` on `main`. The backend (1m 55s), frontend (19s) and
Docker (2m) jobs passed. Pytest reported 37 tests and 12 subtests passed,
one warning and 84% coverage. The advisory Ruff step flagged 12 files.
The formatting check is now required. See the [current workflow runs](https://github.com/sourish-codes/ModelOps-Studio/actions/workflows/ci.yml)
for results on later commits.

## Local snapshot · 29 December 2026

The following notes describe the state before the first push. No GitHub upload or public
server exposure. The earlier Phase 0 prototype was visually approved and
tested separately; all operational evidence below uses the real backend.

## Verified environment

| Environment | Observed facts |
|---|---|
| Windows laptop | Windows 11 x64; AMD Ryzen 5 7235HS 4 cores/8 logical threads; 23.69 GiB RAM; RTX 3050 Laptop GPU 6 GB, driver 591.66; Python 3.14.0; Node 24.14.1/npm 11.11.0; VS Code 1.151.1 |
| Clean cloud validation | Python 3.12.16; independent isolated environment installed from requirements; pip check passed. Actual package versions are recorded in benchmark JSON. |
| Windows runtime | Independent .venv installed all exact Python 3.14 pins, imports and pip check succeeded. No existing environment modified. |
| GPU | CPU-first scope; GPU training not implemented or benchmarked. |

## Core functional evidence

- Real dataset ingestion, CSV/Parquet validation, immutable hashes, dedupe,
  leakage warnings, version persistence and integrity checks: 11 dataset tests.
- Real classification and regression training, genuine MLflow runs, reproducible
  held-out data, cancellation, interrupted-job recovery, bounded queue,
  supervised process cleanup and artifact quarantine: 11 training tests
  (including targeted supervision regression tests).
- Quality-gate pass/fail, corruption detection, explicit reviewer approval,
  atomic release, prediction concurrency, feedback, drift and rollback:
  nine release tests, plus end-to-end API tests.
- Full earlier integrated regression: 30 passed, 12 subtests, both cloud and
  Windows (73.55s on Windows, 84% reported coverage). Four hardening tests
  passed in the clean cloud environment after security review. Final combined hardened Windows suite: **37 passed, 12 subtests**, 75.88 seconds, 84% measured coverage; one non-failing third-party Starlette/httpx deprecation warning. Final clean cloud combined suite: **37 passed, 12 subtests**, 201.35 seconds, 85% total measured coverage.
- Browser on real FastAPI: all 15 pages, dataset creation/checksum inspection,
  real training, evaluation, approval, deployment, prediction, drift, mobile
  navigation, zero JavaScript page errors. Extended session tested restart
  restoration, outcome feedback, schedule creation/disable, retraining,
  second deployment and rollback. Prototype-only figures do not count.
- Clean npm ci, TypeScript checking, Vite production build and full npm audit
  passed, 0 vulnerabilities after upgrading Vite to 7.3.8 and React plugin
  to 5.2.0. Final palette refinements preserve layout and controls.
- Security audit found and fixed the scheduled-disable race, token-bearing
  browser-open port race, upload event-loop blocking, multiple concurrent
  control plane owners, and worker supervision cleanup. Static undefined
  name/syntax lint passed; unfiltered pip audit reported one transitive
  advisory with no upstream fix at the scan time (see SECURITY.md).

## Reproducible final hardened benchmark

[Method and all results](../benchmarks/README.md).
The final clean-environment run recorded matching source hashes at start and
finish and matched the current backend modules. Three actual MLflow random
forest runs over identical splits yielded held-out accuracy 0.910, F1 0.76923,
ROC-AUC 0.95171 and PR-AUC 0.84898. Median actual fit 0.2518s.
300/300 trial requests and 40/40 concurrent rollback requests succeeded,
plus one final verification: **341/341**. Median trial throughput 7.689
requests/s and median HTTP P95 1,281.69 ms; external rollback 0.838s, controller
0.432s. The shared-cloud workload is not a production throughput claim or a
real-world fraud evaluation. Both intentional shifts detected; fixed null
sample yielded a merchant-risk PSI false warning. Earlier slower benchmark
snapshots remain in the results directory.

## Verified final delivery and operational checks

- Windows hardened regression: **37 tests and 12 subtests passed**, 75.88s, 84% total measured coverage. Clean cloud regression: **37 tests and 12 subtests passed**, 201.35s, 85% total measured coverage. The single Windows warning is a third-party Starlette/httpx deprecation; no failed tests.
- Windows actual Chrome acceptance: 15 routes, real synthetic dataset creation, measured training, quality gate, approval, deployment, prediction, drift, mobile, zero JS page errors. Cloud extended tests also verified feedback, retraining, second promotion and rollback using real backend calls.
- Final user-approved Overview layout and burgundy/raspberry/silver palette carried into the actual Windows source and rebuilt with the exact supplied asset hashes. Actual loopback Chrome DOM verified background #D8D6D7, selected nav #550416, Orbit logo dash pattern and wordmark without period; zero page errors. The historical screenshots are earlier verified runtime examples, not a claim that they use the latest palette.
- Actual Docker Desktop 29.10.2 build and runtime smoke passed on the hardened backend with an earlier frontend palette. Isolated localhost port 18009: health healthy, readiness ready, frontend HTTP 200, anonymous API 401, non-root UID 10001, isolated test container cleanly stopped/removed. Final cosmetic asset update was separately built and verified on Windows; no claim that the final cosmetic image was rebuilt in Docker.
- Local server at localhost:8009 verified health and readiness, serves rebuilt exact final assets. Full npm audit 0 vulnerabilities; local Python pinned dependencies imported and pip check passed. Unfiltered pip audit disclosed one known transitive Pillow CVE-2026-137940 without an upstream fix at scan time (see SECURITY.md).
- Reproducible hardened cloud benchmark: three genuine MLflow runs, all 341/341 requests successful, F1 0.76923, rollback 0.838s, and one null PSI warning. Results are measured on defined synthetic local/cloud workload, not a production SLA.
- GitHub Actions and Compose configuration present and parsed; remote CI has not been run. No GitHub upload/public deployment.

## Scope and limitations

The system is a local single-control-plane endpoint. GPU/distributed workers,
Kubernetes, Postgres/Redis/object storage, canary/shadow and external integration
remain optional extensions. The drift test uses privacy-preserving quantized
reference bins and approximate significance, not proof of concept drift or
degradation. Observed quality requires labels. No production security,
regulatory compliance or real-world fraud accuracy claim is made.


## Final interface verification and source preparation (29 December 2026)

- Actual Windows headless Chrome isolated browser acceptance: Home navigation
  was centered to 0.00px within the header at 1440, 1200 and 1024px, with no
  collisions or horizontal overflow; mobile 390px used the existing responsive
  navigation without overflow. The six Home lifecycle stages used the intended
  graduated wine/raspberry backgrounds and accessible text contrast
  (4.85:1-16.46:1). Existing workspace geometry and controls were preserved.
- Both Overview and Monitoring traffic charts passed empty, sparse and
  multi-bucket scenarios using real isolated ReleaseService prediction
  records with controlled test timestamps. The empty fixture gave zero
  requests, one request filled a legitimate time-series bucket, and ten
  requests across four occupied minutes yielded ten total live requests.
  Example mode contained no measured input markers, did not affect metrics,
  and was explicitly labeled. Failed refresh presented unavailable telemetry,
  not zero. Reduced-motion behavior passed; zero JavaScript page exceptions.
- Live page assets served byte-for-byte by the Windows loopback app, and
  the source manifest was verified. No actual user runtime data was changed.
  Local source is prepared for Git repository use, without a remote or upload.


- Final local repository-preparation rerun: **37 tests passed and 12 subtests
  passed**, 78.57 seconds, 84% total backend coverage. The existing Starlette
  deprecation warning was non-failing. Dependency consistency and CI/Compose
  YAML parsing passed. Final browser acceptance also verified the shared 4px
  wordmark spacing without a trailing period, no navigation offset or overflow,
  no chart JavaScript exceptions, and current synthetic-only screenshot renders.
- The local Git main branch has a reviewed staged initial source snapshot. No
  configured Git author identity was present, so there is no initial commit yet.
  The owner can supply their preferred repository-local Git identity before
  committing. No remote was configured and no data was sent to GitHub.
