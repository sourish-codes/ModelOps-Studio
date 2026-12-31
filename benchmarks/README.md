# Reproducible CPU lifecycle benchmark

Run from the repository root after installing the pinned Python dependencies and development test dependencies:

```bash
python benchmarks/run.py
```

Optional: `python benchmarks/run.py --requests 80 --output benchmarks/results-local`. The configurable range is 50–110 requests per trial to keep this short, bounded workload under the local API's rate limit. Each invocation creates a new temporary database, unique local role tokens, a new MLflow tracking/artifact directory, and real model artifacts. Temporary storage is removed when the process exits. It does not open a network listener, contact cloud services, alter an existing ModelOps workspace, publish the code, or include tokens in reports.

## Workload

- Generate **1,500 synthetic transaction-risk rows** using seed 42. This deliberately artificial case demonstrates the engineering pipeline; its results are not financial fraud-detection evidence.
- Submit three real training jobs in sequence with the same immutable dataset bytes, model family and configuration: random forest, 40 trees, maximum depth 8, balanced class weights, seed 42. Each uses an independent version of the same model name with reproducible stratified 60/20/20 train/validation/held-out splits. Fit preprocessing on training data only.
- Poll the authenticated job endpoint until completion. Inspect the genuinely completed MLflow run and matching dataset SHA-256. Read measured training and held-out evaluation metrics from the registered model.
- Apply a configured quality gate (minimum F1 .5, minimum held-out sample count 20, and built-in checksum/schema/size checks). Independently approve as reviewer and deploy as local administrator only after passing.
- Exercise 100 authenticated `POST /v1/predict` calls per trial, with four concurrent clients using Starlette TestClient over FastAPI's actual in-process ASGI HTTP handler. This includes request validation, authorization, real scikit-learn model execution, version capture and telemetry writes. It is **not** a TCP/LAN/network or GPU load test.
- Use a fixed pseudorandom sample of held-out rows (seed 733) for trials 1 and 3. Trial 2 introduces a large controlled distribution change by adding 10,000 to each amount and replacing region with a new category. Outcome labels are not interpreted after modifying inputs; shifted-workload sample classification scores are explicitly null.
- Calculate real feature drift for each version across the recent 60-minute observation window with a minimum 50 successful incoming samples. Version filters isolate the three workloads. The comparison uses the training-reference distributions, quantized numeric bins (KS/PSI) and categorical indexed frequencies (JS divergence/unseen category rate), with the actual configured thresholds in the JSON report. A null workload may still flag an individual feature through statistical variation; record that result rather than relabeling it. The deliberately shifted two-feature scenario supports detection evidence, **not** a general false-positive or false-negative-rate estimate. There is no independent prior prediction window within this short benchmark, so prediction/confidence-shift comparison may report insufficient data.
- After the third deployment, start 40 actual prediction requests at concurrency 4, issue a rollback to the second approved version concurrently, and check all returned model IDs belong to either the prior active approved version or the newly restored approved version. Timing overlap measures continued availability, not an independent probe of the router's internal capture instant. Count the request intervals that overlap the rollback HTTP request; then issue another prediction and verify that it reports the restored version.

## Measurements and limitations

| Measure | Definition |
|---|---|
| Fit time | Pipeline fit duration measured by the real training worker. |
| Job worker duration | Durable job's recorded worker start-to-finish interval. |
| Job submit to observed complete | Client clock across job creation, dispatch, subprocess startup, dataset validation, MLflow tracking, training, evaluation, artifact publication and polling; includes up to one polling interval. |
| MLflow duration | Recorded run end minus start when the local tracking client reports FINISHED. |
| RSS | Maximum sample of parent + descendant process resident memory about every 50 ms while the job runs. Shared memory may count more than once; this is not precise model-only peak memory. |
| Predict throughput | Completed HTTP attempts divided by workload wall-clock runtime, and successful attempts divided separately. |
| Request latency | Individual HTTP round-trip from the benchmark client's monotonic clock; percentiles include concurrent request scheduling/telemetry. |
| Server inference latency | Model service's separately recorded processing time; excludes some frontend and telemetry overhead. |
| Held-out correctness | Trainer's classification metrics for the 300 held-out observations. Unmodified request sample metrics use observed HTTP predictions on the fixed sample only. Shifted inputs have no asserted ground truth. |
| Drift | Exact version's feature-level drift analysis and detailed report based on observed requests, not a fabricated score. |
| Deployment/rollback | Actual request and controller durations, candidate preparation duration, concurrent traffic results, restored version check. |

The report records package versions, OS and CPU metadata, visible memory, cgroup limits when exposed, seeds, snapshot hashes for all backend Python modules before and after the run, and Git revision if available. The cloud machine is not the owner's Windows RTX 3050 laptop; CPU use, cgroup restrictions and concurrent local tasks can vary between runs. **No claim of production capacity, network performance, universal latency, GPU benefit, or regulated risk-model quality follows from this benchmark.** No artificially generated metrics are inserted.

## Export

- `results/lifecycle-cpu.json`: full structured benchmark, evidence and metadata.
- `results/lifecycle-cpu.csv`: one row per training/deployment/prediction trial.
- `results/drift-features.csv`: observed feature-level drift metrics and statuses.

The JSON reports include nullable values where a metric is not applicable or evidence is insufficient, and distinguish zero from missing. The three repeated trials are comparable on the deterministic training configuration; shifted inference workload measurements are identified explicitly rather than presented as independent identical traffic. Re-run if source snapshot hashes change.

During the recorded concurrent random-forest benchmark, scikit-learn emitted repeated internal warnings about propagation of thread-local configuration/warning filters when calling `sklearn.utils.parallel.delayed`. All request statuses and returned model identities remain recorded independently. These warnings, artifact references and shared cloud scheduling mean the measured latency is observational rather than a tuned production result. The benchmark does not suppress or convert warning messages into successful results.

## Historical integration snapshot

Three runs finished with identical held-out splits and metrics: accuracy **0.910**, F1 **0.76923**, ROC-AUC **0.95171**, PR-AUC **0.84898** on 300 held-out rows. Each successfully registered a real FINISHED MLflow run and 149,073-byte artifact. There were 300/300 successful trial requests; median observed throughput was **3.98 requests/s**, median trial HTTP P95 **2,591 ms** in this shared cloud workload, and median model fit **0.299 s**. These timings were not measured on the owner's computer.

Rollback restored version 2 from version 3, with all 40 concurrent predictions succeeding, including 10 whose intervals overlapped the rollback request. The external rollback request took **7.198 s** (controller 6.381 s), so the proposed sub-five-second target was not met. The final restored-version prediction succeeded. Across trial, rollback and follow-up traffic the monitoring endpoint counted 341 successful requests and zero failed requests.

For the two explicitly shifted features, the 100-request shifted scenario flagged amount (PSI 9.998) and region (new category). The unmodified fixed held-out sample also triggered a merchant-risk PSI warning (0.298); the same fixed sample repeated in trial 3 produced the same warning. This illustrates sampling-driven false alarms and is not two independent false-positive estimates.

**Revision caveat:** the backend's `modelops/release.py` changed on disk during this run while other backend source hashes remained unchanged. The running ASGI process had imported its release implementation at startup. The archived `lifecycle-cpu-integration-snapshot.json` records both source snapshots and explicitly sets `source_unchanged: false`. The measurements describe that tested development snapshot, not a claim to have benchmarked every later source change. Re-run on a quiescent source tree before comparing release versions or making performance claims about the changed implementation.

## Pre-hardening settled-source cloud rerun

The identical three-trial harness was repeated with the backend source tree held unchanged. The final report's `source_unchanged` is **true** and all recorded source SHA-256 hashes were independently matched to the backend files at completion. The archived files with the `-pre-hardening` suffix contain these observations:

| Metric | Final measured result |
|---|---:|
| Training trials and verified MLflow runs | 3/3 |
| Held-out test indices / metric range | Exact same indices; F1/accuracy range 0.0 |
| Held-out accuracy / F1 | 0.910 / 0.76923 |
| Held-out ROC-AUC / PR-AUC | 0.95171 / 0.84898 |
| Trained artifact size | 149,072–149,073 bytes |
| Median pipeline fit | 0.2384 s |
| Concurrent trial traffic | 300/300 successful, 0 failed |
| Median trial throughput / HTTP P95 | 3.763 requests/s / 2,293.38 ms |
| Rollback external request / controller time | 4.309 s / 3.122 s |
| Concurrent rollback traffic / overlapping intervals | 40/40 successful / 12/12 successful |
| Observed restore | v3 → v2; 8 overlapping responses v3, 4 v2 |
| Monitoring total | 341/341 successful including follow-up prediction |
| Full isolated benchmark runtime | 179.81 s |

The second rollback was under five seconds in this specific local benchmark; the prior snapshot's rollback did **not** meet that target. Timings vary, as the two reports demonstrate.

Both deliberately shifted features were flagged again (amount PSI 9.998; previously unseen region rate 1.0). The fixed null sample still flagged merchant-risk PSI 0.298; this limitation is included rather than omitted. The repeated null sample uses the same held-out indices, so these are not independent statistical trials measuring a generalized false-alarm rate. The final rerun also produced scikit-learn's internal parallel configuration warning on some concurrent calls, as documented above; there were no failed prediction responses in either recorded benchmark.

## Final hardened build, clean environment

After the runtime lock, worker supervision, scheduler/launch safety and upload-offload changes, the complete harness was run for a third time using the newly installed isolated environment (`.venv-clean/bin/python`). This is the final benchmark: source hashes were identical at start/end and independently matched every current backend Python module. The three files without a historical suffix contain this hardened-build evidence.

| Metric | Final hardened-build measurement |
|---|---:|
| Reproducible training jobs / verified MLflow runs | 3/3 |
| Held-out accuracy / F1 | 0.910 / 0.76923 |
| Held-out ROC-AUC / PR-AUC | 0.95171 / 0.84898 |
| Held-out index hashes | Identical; accuracy and F1 range 0.0 |
| Trained artifact size | 149,072–149,074 bytes |
| Median pipeline fit | 0.2518 s |
| Submit-to-observed-done job durations | 63.347 s, 16.088 s, 12.604 s |
| Concurrent trial traffic | 300/300 successful, 0 failed |
| Median trial throughput / HTTP P95 | 7.689 requests/s / 1,281.69 ms |
| Rollback external request / controller time | 0.838 s / 0.432 s |
| Concurrent rollback traffic / overlapping intervals | 40/40 successful / 14/14 successful |
| Observed restore | v3 → v2; 9 overlapping responses v3, 5 v2 |
| Monitoring total | 341/341 successful including the final restored-version request |
| Full isolated benchmark runtime | 140.30 s |

The third rollback was under the proposed five-second target; the integration snapshot previously missed it. The three sets of measurements reflect differing source snapshots/environments and shared cloud scheduling, not a controlled optimization speedup comparison. In particular, the clean environment's first cold startup took materially longer than subsequent jobs even though actual fits were much shorter.

The deliberately shifted amount (PSI 9.998) and unseen region (rate 1.0) were again correctly identified. The repeated unmodified fixed sample still flagged merchant-risk PSI 0.298 as a sampling-related warning; the benchmark does not reclassify it as a genuine population shift. All prior actual results remain in the archival files with `-integration-snapshot` and `-pre-hardening` suffixes.
