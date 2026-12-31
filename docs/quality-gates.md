# Automated quality gates

A policy evaluates candidate evidence before human approval. Examples:
minimum F1/recall, maximum RMSE/MAE, maximum latency, artifact size limit,
minimum sample size, baseline tolerance, schema compatibility, and trusted
artifact integrity. Use only conditions defined by the running endpoint; the
OpenAPI contract and implementation are authoritative.

The gate decision records the model ID, metric values, threshold(s), result
and reason(s). Missing or incompatible metrics must not be treated as passing:
a regression model cannot satisfy a classification-only F1 requirement merely
because the field is absent. A checksum mismatch is a block, not a warning.
An invalid/negative threshold should be rejected before evaluation.

A **passed** gate is eligibility for review, not authorization to release.
Reviewer or administrator approval with a reason is a separate server-side
operation. Model-specific policies must not silently approve future versions.
When evidence or integrity fails, preserve the existing active deployment.

Boundary tests: threshold equality; failed conditions; absent metric;
classification/regression mismatch; artifact tamper; approved but incompatible
candidate; concurrent review and deployment. See [verification](verification.md)
for actual evidence.
