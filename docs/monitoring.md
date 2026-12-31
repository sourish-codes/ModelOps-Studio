# Operational and model monitoring

Monitoring consumes evidence from actual prediction attempts. Identify the
observation window, model/version, total/success/error counts, latency
percentiles, prediction distribution, feature changes and resource sampling
where supported. P95 describes a sample distribution, not a general
service guarantee; small sample counts make tail estimates noisy.

Outcome labels may arrive after requests. Store a reference to prediction ID,
associated model version, validated label and feedback timestamp. Reject
duplicates and mismatched outcomes. Measured model quality only uses labeled
observations, with their sample count and window explicitly visible. No label
means unknown quality, not a fabricated success.

Prediction telemetry stores **quantized feature bins/category indices**,
not raw request feature values. It retains outputs, model/version, request
IDs, timing, success status and applicable class metadata. Feedback stores
associated labels. Events are periodically pruned to a target 10,000 records
and seven-day history; the batched prune can temporarily retain up to
10,127 events. Query reports use explicit windows. This is bounded retention
during operation, not a service guaranteeing deletion while it is shut down.

Retention must remain bounded. Preserve decision-critical audit history
without retaining sensitive raw input unnecessarily. Report which input
summaries are stored and for how long. This local project uses synthetic data
for demonstrations and should not be repurposed as an unrestricted personal
data logger.

Alerts include severity, evidence, associated version, status,
acknowledgement and history. Repeated evidence should be deduplicated or
subject to cooldown. An acknowledgement does not prove a warning resolved.


## Traffic charts

Overview Prediction activity and Monitoring Request traffic share a bounded
area chart. Up to one hour, counts retain the service's one-minute buckets;
24-hour views aggregate into 15-minute buckets. Wider supported observation
windows use 60-minute buckets. Only the recorded counts are aggregated; empty
intervals in an otherwise verified response render as zero, while older gaps
potentially outside the bounded retention cap remain unavailable. Invalid or
failed responses are explicitly unavailable, not zero. Curves interpolate each
measured point without overshooting either endpoint.

The accessible Live and Example controls keep the actual series separate from
the illustrative preview. The Example chart defaults only when fewer than
three distinct populated time buckets are available (or the live response is
unavailable), is explicitly labeled, and never contributes values to metrics,
the backend, or persistent records. Users can always choose Live. Example
axis labels describe relative progression rather than invented timestamps.
