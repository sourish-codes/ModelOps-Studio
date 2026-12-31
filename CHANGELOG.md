# Changelog

## Unreleased — local development candidate

- Initial local-first ModelOps Studio lifecycle architecture: immutable dataset versions, bounded training jobs, experiment tracking, model evaluation and quality-gate decisions.
- Model registry, explicit approval, version-aware deployment/prediction, rollback, telemetry, statistical drift, alerts and controlled retraining.
- Premium React/TypeScript workspace based on the Phase 0 design, with the approved burgundy, raspberry and silver palette and Orbit logo.
- Local startup, Docker/Compose definitions, local-compatible CI configuration and engineering documentation.

This is an implementation checkpoint, not a published release. See
[verification](docs/verification.md) for tests and measurements actually executed.
No repository has been published, and remote CI has not run.

### Local engineering and verification checkpoint (29 December 2026)

- Phase 0 prototype verified; actual React/TypeScript application connected to real FastAPI state.
- Dataset versions, bounded subprocess jobs, MLflow, classification/regression, evaluation gates, trusted artifacts, approval, atomic deployment/rollback, prediction and feedback, drift/alerts, retraining and scheduling.
- Independent security hardening for runtime lock, worker reaping, scheduler race and token-safe launch.
- Real three-trial CPU benchmark with historical snapshots and final source hashes; see benchmarks/README.md.
- No GitHub upload. Remaining verification and known dependency advisory documented.


### Final local UI and repository preparation (29 December 2026)

- Refined the shared Orbit wordmark spacing, centered desktop Home navigation,
  centered the announcement, colored Home lifecycle stages, and added smooth
  reduced-motion-aware workspace transitions and sidebar spacing.
- Replaced single-point traffic and separate request bars with consistent
  bounded-window smooth area charts. Live data aggregates actual recorded
  requests, missing intervals are zero-filled only within observed bounds,
  retention-capped gaps remain unknown, and unavailable observations are not
  reported as zero. The distinct explicitly labeled Example view is visual
  only and never contributes to metrics or persistence.
- Prepared source, local tests, CI configuration, security disclosure and
  repository hygiene. Runtime credentials/data and generated frontend assets
  are excluded from Git, while the separate source archive includes built
  assets and a SHA-256 manifest for local use. No GitHub upload or remote CI.
