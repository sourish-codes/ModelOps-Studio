# Controlled retraining

Retraining is a proposed training job, not an automatic release promotion.
A manual request, reviewed new labeled data or an evidenced alert may motivate
it. The request identifies a **verified labeled** dataset version, compatible
model and reason/trigger, and records the exact resulting job/run/candidate.

When no appropriate labels exist, request review/data collection instead.
Ensure new data uses consistent target semantics and chronological provenance;
do not merge a held-out evaluation set into training simply to improve the
reported metric. A queue and deduplication/cooldown policy prevent repeated
alerts from generating endless jobs.

Candidates created by retraining pass the same evaluation, quality gates,
approval and release checks as an original training job. The prior release
remains active until the new version is explicitly approved and deployed.
If training or review fails, preserve history and investigate. The API also supports administrator-managed persisted schedules with
intervals of 15–43,200 minutes. The local scheduler checks periodically while
the worker is enabled and queues reviewed labeled-dataset requests; a
five-minute same-model/dataset cooldown limits duplicate retraining requests.
It records schedule attempts/skips, and administrators can disable a schedule.
A scheduled job still requires explicit evaluation/approval/deployment.
Schedules operate only while the local app runs; no OS/cloud scheduler or
external notification service is implied. Verify scheduled delivery before
claiming its reliability. Manual controlled retraining is the primary
end-to-end demonstration.
