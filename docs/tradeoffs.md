# Trade-offs, limitations and future roadmap

## Decisions

| Choice | Benefit | Cost/limit |
|---|---|---|
| Local modular monolith + isolated trainer | Reproducible setup and clear contracts on laptop | No distributed failover |
| SQLite metadata | ACID transactions and local durability, little setup | One write-heavy control plane; not a multi-tenant DB cluster |
| Content-addressed artifacts | Immutable bytes, dedupe, integrity | Hash alone does not replace trusted provenance |
| Scikit-learn pipelines | Correct preprocessing and reliable CPU estimators | Not custom deep learning or distributed fitting |
| MLflow | Standard run tracking | Additional dependency/store and reconciliation boundary |
| Explicit review | Safety and accountability before release | Human step; intentionally no auto-promote |
| Single in-memory active model process | Straightforward version capture and atomic switching | Scaling needs a shared release generation protocol |
| Scoped local role tokens | Meaningful server boundaries without external IdP | Not enterprise account lifecycle or SSO |
| Bounded telemetry | Local privacy/resource controls | Limits long-window statistical power |
| Statistical drift | Transparent measured evidence | Input change does not establish causal degradation |

## Scope limitations

The synthetic classification and regression use cases demonstrate the lifecycle
and methodology, not real business model quality. Environment, split and
workload details govern metrics. Browser interaction does not prove operational
quality. Dependency scans are point-in-time and no production/security
certification is claimed.

Availability under machine or disk failure, replica failover, workload
isolation across tenants, horizontal scaling, backup restore, advanced
secret-management and external identity are not guaranteed by the local
architecture. Track any required but unverified core functions in
[verification](verification.md); do not quietly reclassify them as optional
to call the project finished.

## Optional extensions

After local correctness and benchmark evidence:
- GPU training and paired CPU/GPU measurement on compatible hardware
  (verify CUDA execution independently).
- Distributed workers, PostgreSQL metadata, Redis-backed durable queue,
  object-storage artifacts, Kubernetes or managed cloud deployment.
- Canary/shadow releases, version-aware gradual traffic routing and an
  independently specified rollback protocol.
- Automated tuning with leakage-safe final holdout, scheduled labeled data
  acquisition and retraining review.
- Integrate with InferenceX for efficient serving or CloudForge for
  infrastructure through explicit compatible version/artifact contracts.
- Multi-user/tenant identity and privacy controls.

These are not done by implementing buttons or a mockup. They need separate
scope, tests, measured results and any required explicit approvals.
