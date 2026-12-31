# Model registry and lineage

The registry organizes immutable candidate versions, not overwriteable
filenames. Each record associates its model ID and version with:
dataset version/hash, problem, algorithm, configuration, training job,
MLflow run reference, feature and output schema, evaluation evidence,
artifact path managed by server, checksum and lifecycle metadata.
Candidate, review, release and archive states should be presented distinctly.

A model card contextualizes the intended use, limitations, dataset provenance,
metrics, known risks and compatible schema. Do not infer real efficacy from
synthetic transactions or demand. Model metadata is not a security signature.

The artifact is emitted by the trusted internal trainer. No upload endpoint
may ingest arbitrary executable/pickle/joblib models. Check that the record
identifies the intended path beneath the artifact root and verify SHA-256
before loading. Checksum matching does not mitigate a malicious local actor
who can change both metadata and content.

Approve or reject exact candidate IDs, not ambiguous names or mutable
"latest" aliases. Preserve decision reasons and history. A deployment
references a specific registry ID and a separate release record so failure or
rollback does not rewrite the model artifact.
