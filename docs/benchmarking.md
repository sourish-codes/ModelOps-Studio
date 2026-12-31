# Benchmark methodology

Engineering evidence is derived from actual workload measurements. Placeholder
metrics, UI fixtures and theoretical hardware capabilities are not benchmarks.

## Protocol

1. Record OS, CPU/core count, available RAM, GPU if relevant, Python and
   library versions, source revision, seed, dataset checksum and size, split
   and model configuration. Record process/thread limits and whether timing
   uses a warm or cold runtime.
2. Use a fresh isolated benchmark data directory and deterministic synthetic
   data. Avoid altering existing user lifecycle state or storing real
   credentials in reports. Publish sanitized JSON/CSV with actual values and
   configuration, not tokens/private observations.
3. Separate model training time from evaluation and serialization. Run repeated
   comparable trials; report per-run values plus median/range. Memory sampling
   must note process boundary and sampling interval. Reproducibility is a
   measured tolerance, not solely a seeded config.
4. Prediction: send known typed inputs for the exact active model; measure
   HTTP end-to-end and model runtime separately. Record total successful,
   failed and rejected requests; throughput = successful requests / elapsed
   time, and P50/P95/P99 over intended samples. Do not discard failures from
   success-rate calculation.
5. Deployment/rollback: measure candidate load/check/warm-up, activation and
   first fresh response version. Under overlapping predictions record complete
   response version IDs and distinguish failures. Inject a corrupted artifact
   or failing gate and verify the prior active release remains.
6. Drift: generate independent fixed-seed no-shift and known-shift scenarios
   (numerical location/scale, categorical, missingness, prediction changes).
   Specify feature reference/window size, test thresholds and correction
   method; measure detections/false positives and sensitivity across sample
   sizes. Label unsupported conditions explicitly rather than inventing
   results.
7. Reliability: exercise interrupted/cancelled/failed jobs, restart,
   simultaneous release requests, duplicate feedback and invalid datasets.
   Distinguish controlled failures from unexpected failures.

## Required result metadata

A report should include:
- `schema_version`, UTC measurement timestamp, reproducible configuration,
  source revision/hash and hardware/software fingerprint;
- dataset/version/sample counts, seeds and exact workload;
- trial results, unit labels, timing boundary, error counts;
- metric selection/split and baseline definition;
- limitations, unresolved findings, and links to verification.

Keep raw and summary measured values where permitted. Use CSV columns with
unambiguous units, e.g. `prediction_count`, `elapsed_seconds`,
`throughput_success_per_second`, `p95_http_ms`, `failures`.
For quality comparisons use same problem, dataset and split.

## Proposed engineering targets (not measured guarantees)

- Repeat training within documented numerical tolerance.
- Detect intentionally introduced artifact corruption.
- Block every gate-ineligible candidate in the test scope.
- Keep prior healthy active model after failed promotion.
- Aim for warmed compatible rollback <5 s.
- Aim for >=99% request success under a defined sustainable workload.
- Measure drift behavior against defined controlled scenarios.
- Identify interrupted jobs correctly.
- Aim for 85% measured core lifecycle coverage and clean install.

Actual benchmark artifacts belong in `benchmarks/` and the verification
report. **No measured numbers are supplied by this method document.**
