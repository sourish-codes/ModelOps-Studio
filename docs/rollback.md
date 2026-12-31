# Rollback

A rollback restores an exact, previously eligible model version. It is not
deleting the newest model, changing its bytes or inserting a fake historical
activation. A reviewer/operator supplies a reason and the release controller
re-runs trusted artifact integrity and runtime checks before switching.

A missing/corrupted historical artifact must block rollback. If the current
active model is healthy keep it serving. If no release is healthy, return an
explicit unavailable state and investigate integrity; never load a random
artifact. Audit the attempted transition, reason, and result.

When a request already captured a model handle, the subsequent version change
should not mutate that handle. Concurrency tests should assert response version
IDs under overlapping predictions and deployment or rollback. Verify before/
after active references and response behavior.

Measure actual rollback duration from operation start through validated
activation and first fresh prediction. A warmed-model goal of under five
seconds is a proposed experimental target, not an observed result until
repeatable measurements exist. See [benchmark method](benchmarking.md).
