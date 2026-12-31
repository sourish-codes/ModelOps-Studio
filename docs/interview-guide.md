# ModelOps Studio — technical interview guide

Use this as a study aid, not a script to claim features not yet verified.
Answers explain architectural choices for the local platform and identify
important distinctions. Use actual measured results from the verification
report in an interview, including failed experiments and known limitations.

## Architecture and MLOps

**1. What problem does ModelOps Studio solve?**

It manages the lifecycle around a machine learning model: ingest and version
data, execute a reproducible job, evaluate evidence, review, deploy, predict,
monitor, decide on retraining and roll back. Reliability and traceability,
rather than novel ML mathematics, are the central engineering contribution.

**2. How is MLOps different from DevOps?**

DevOps automates software development, testing and delivery. MLOps extends
the lifecycle to data, feature transforms, model/version/evaluation artifacts,
statistical monitoring and controlled retraining. A source revision alone
cannot reproduce a model when the data changes.

**3. How does this differ from InferenceX and CloudForge?**

InferenceX optimizes prediction serving. CloudForge demonstrates
container/infrastructure operations. ModelOps Studio governs the transition
from data/experiment to reviewed model release; it deliberately keeps the
predictor simple and doesn't reinvent container orchestration.

**4. Why a modular monolith?**

A local single-process API with separate training subprocess and clear module
contracts minimizes operations/setup burden while exercising persistence and
failure boundaries. Microservices introduce network failures, distributed
transactions and deployment complexity before local correctness is proven.

**5. Which components did you implement and which are libraries?**

The application owns versioning, lifecycle metadata, job supervision,
evaluation-policy decisions, review, release control, feedback and drift
workflow. Scikit-learn implements estimator math/preprocessing; SciPy
implements numerical methods; MLflow handles tracking; FastAPI/Pydantic
provide HTTP and typed validation, React renders the interface.

**6. How do control and data planes differ?**

The control plane authorizes, schedules and changes durable state. The data
plane performs dataset processing, model fitting and prediction. Operational
requests coordinate work without performing unbounded computation inline.

**7. Why use local-first deployment?**

It works without mandatory paid services or cloud credentials, uses a
reproducible CPU environment and makes the demo portable. Its local success
does not establish cloud-scale SLAs or multi-tenant safety.

**8. How can this evolve into a distributed platform?**

Move metadata to a shared database, coordinate jobs through a durable queue,
store immutable artifacts in object storage, make workers idempotent and
introduce shared release generation and health routing. Each change needs
failure and concurrency tests; simply adding Kubernetes does not solve them.

## Data and experiments

**9. Why are immutable dataset versions necessary?**

A reproducible run must point to exact data bytes and schema. Replacing an old
filename silently changes training evidence and invalidates comparisons.
Create new identities while preserving old provenance.

**10. What does SHA-256 establish?**

It identifies exact file content and detects accidental corruption when
compared with trusted metadata. It does not prove provenance or defend against
an attacker with simultaneous database and file write access.

**11. What is content-addressed deduplication?**

Store identical bytes once using their digest, then reference that artifact
from logical version records. Keep metadata for intended context separate so
content equality doesn't erase lineage.

**12. What data-quality checks matter?**

Check allowed schemas, required columns, type errors, missingness, non-finite
values, duplicates, physically implausible ranges, target validity and class
imbalance. Report suspicious leakage for review, and fail explicitly when
training cannot proceed.

**13. How does data leakage happen?**

A feature might include post-outcome information, a duplicate target,
future observation, or a transform fitted using evaluation samples. Training
can appear excellent while future predictions fail. Fit preprocessing only
on training data and review real feature availability.

**14. Why three splits?**

Training fits transformation and model parameters; validation supports model
and hyperparameter selection; held-out test estimates final performance
after selection. Repeatedly tuning with test metrics turns the held-out set
into validation data.

**15. When should you stratify?**

Classification often benefits from preserving class ratios in each split,
particularly with imbalanced targets; ensure each class has enough examples.
Stratifying a time series or grouping related users across partitions can
violate the appropriate sampling design.

**16. Why use chronological splitting for demand?**

A forecast only knows past features. Random splitting risks training on
future market observations and measuring unrealistic performance on previous
ones. Chronological holdout respects the information boundary.

**17. What does reproducibility mean beyond a random seed?**

Record exact dataset version/hash, feature order, split, preprocessing,
algorithm and hyperparameters, dependency/code revisions, hardware and
threading. Floating point differences may require a numerical tolerance.

**18. What is MLflow's role?**

MLflow stores actual experiment/run metadata, parameters, metrics and artifact
references. The application links its own job/model/release metadata to
those records and handles review/promotion; it shouldn't reimplement
tracking storage just to make a dashboard.

**19. What if MLflow or artifact writing fails?**

Record a failure/interruption and avoid publishing a supposedly successful
candidate. Reconcile any partially recorded tracking entries with durable
job IDs. The active release is independent and should remain intact.

**20. Why synthetic transaction and demand data first?**

It is reproducible, license-clean and avoids personal data. Classification
and regression exercise distinct metrics and split constraints. Performance
on synthetic data is not evidence of real fraud or demand efficacy.

## Training and evaluation

**21. What is an estimator pipeline?**

A sequence of fitted preprocessing and final estimator components. It
transforms production inputs with the same learned imputation/encoding/
scaling as training and avoids inconsistent feature preparation.

**22. Why allowlist algorithms and hyperparameters?**

Unrestricted code/objects are execution and resource-consumption risks.
A validated model configuration constrains supported operations and makes
runs reproducible. Bounds protect both latency and system memory.

**23. When would you choose logistic regression over random forest?**

Logistic regression is a useful linear classification baseline and often
interpretable/efficient. Random forest captures nonlinear interactions but
may use more memory and inference time. Compare on the same validation data
with workload-appropriate metrics.

**24. What is regularization?**

A penalty or constraint that discourages overly complex parameter choices.
For ridge regression, an L2 penalty shrinks coefficients, typically trading
training error for better generalization. Its strength is a hyperparameter
selected on validation evidence.

**25. Why can't accuracy alone evaluate rare events?**

A model predicting the majority class always can score highly while failing
all rare positives. Precision, recall, F1, class counts and PR-AUC help expose
the important errors.

**26. Explain precision and recall.**

Precision = TP/(TP+FP): correct positive predictions among predicted
positives. Recall = TP/(TP+FN): recovered positives among actual positives.
Threshold adjustment generally changes their trade-off; choose it in context.

**27. What is F1?**

The harmonic mean `2PR/(P+R)` rewards balance between precision and recall.
It is not a complete decision criterion if false positives and negatives
have different costs. Undefined denominators need explicit handling.

**28. What is the difference between ROC-AUC and PR-AUC?**

ROC-AUC compares true-positive and false-positive rates across thresholds.
PR-AUC compares precision and recall and can be more revealing in
imbalanced positive-event scenarios. Both require suitable scores/labels.

**29. What does a confusion matrix show?**

It cross-tabulates true and predicted classes. For binary classification
the cells are TN, FP, FN and TP, from which per-class errors and many metrics
are derived. Axis conventions must be labeled.

**30. Compare MAE, RMSE and R².**

MAE averages absolute error; RMSE squares error before averaging, then
returns original units and penalizes large errors. R² quantifies error
relative to a mean baseline and may be negative. Match the metric to the
cost of forecast errors.

**31. Why compare against a baseline?**

It establishes whether complexity creates measurable value. Use a majority
classifier or simple constant/linear regression baseline on identical data
and split. Comparing unrelated datasets or tuning histories is not fair.

**32. How do you measure training performance?**

Define dataset size, algorithm, config, machine, repetitions and timing
boundary. Separate fitting, evaluation and saving where possible; report
actual durations/memory and variability. A SQL query or UI speed doesn't
prove model fitting optimized.

## Orchestration, registry and release

**33. Why use a durable training job queue?**

Model fitting may take longer than an HTTP request and consume cores.
Persist ID/config/status before execution so the UI can poll, workers can
recover states and retries/cancellation remain explicit.

**34. Why execute training in a separate process?**

Isolated fitting avoids blocking the API event loop and allows targeted
termination/timeouts. A dedicated bounded worker limits resource contention.
Process isolation alone isn't a sandbox for arbitrary user code.

**35. What is a job state transition invariant?**

A job may move only through permitted states; a cancelled or failed job
cannot be reported completed because a late worker result appeared.
Registering a candidate requires finalized evidence and artifact bytes.

**36. How do you cancel a training job safely?**

Mark the durable request, signal only its supervised child, wait a bounded
interval and persist the resulting terminal state. Ensure a cancelled child
can't finalize a registered artifact. Never terminate unrelated Python
processes.

**37. What happens if the process crashes?**

Persisted job records survive. Reconcile stale active states to interrupted
or an explicitly capped recovery path, and verify finalized artifacts rather
than assuming success. Keep the prior committed deployment unaffected.

**38. What is a model registry?**

A structured catalog of immutable model versions and metadata: training
dataset/job/run, schema, evaluation, artifact/hash and review state. It
preserves lineage and supports selecting exact versions for deployment or
rollback.

**39. What is a model card?**

Documentation of intended use, dataset/provenance, model algorithm/schema,
metrics, limitations and relevant risks. It contextualizes numerical
evidence; it doesn't replace independent evaluation.

**40. Why are quality gates separate from approval?**

A gate applies automatic measured policy conditions. Approval is an
authorized human risk/release decision. Passing a threshold is necessary
eligibility, not a grant to replace the production/active model.

**41. Why might a model pass quality yet fail deployment?**

The artifact could be missing/corrupted, runtime initialization could fail,
schema could be incompatible or warm-up prediction could be invalid. Reload/
health checks provide a second safety boundary after review.

**42. What does atomic model deployment mean?**

Prepare and verify a new runtime while the old one remains available, then
make an indivisible active-reference change under a synchronized operation.
A failed candidate leaves the prior active reference untouched.

**43. How are predictions during model switching handled?**

Capture the exact model handle/version at request start and use it throughout
the prediction. Subsequent activation changes future requests, not the
existing handle. Include the version in every result to make this testable.

**44. How do SQLite transactions and locking help?**

A short transaction groups related state changes; a local release lock
serializes conflicting operations and prevents inconsistent active handles
within the supported process. Avoid long-running fitting inside a metadata
transaction.

**45. How do you test concurrency?**

Overlap simultaneous release operations and prediction requests, injecting
errors where possible. Assert every returned version identifies a valid
captured release, successful state transitions are consistent and failed
operations don't overwrite healthy state.

**46. What does rollback restore?**

Activate a specific eligible prior version after revalidating its integrity
and runtime. Keep immutable artifact/history records; preserve the reason,
new activation and timing rather than deleting or rewriting versions.

**47. How would you implement canary deployment later?**

Route a small, version-tagged portion of comparable traffic to a separately
warmed candidate, evaluate measured guardrails and promote or roll back based
on explicit rules. The initial local active-pointer release is not a canary.

## Monitoring, drift and continuous training

**48. How do request latency and throughput differ?**

Latency is elapsed time per operation; throughput is completed requests per
time interval. P50, P95 and P99 are percentiles of measured latency. Specify
concurrency, cold/warm state, sample count and include errors in success rate.

**49. How can you measure real model quality after deployment?**

Link subsequent actual labels to prediction IDs and model versions, validate
and deduplicate feedback, and compute appropriate metrics over labeled
observations with their counts/windows. Unknown labels are not successes.

**50. What is data drift?**

A measurable change in the input feature distribution relative to a reference.
It may signal a need for review; by itself it doesn't show the model's
feature-to-target relationship or output quality changed.

**51. Distinguish prediction drift, data drift and concept drift.**

Prediction drift changes output distribution; data drift changes input
distribution; concept drift changes the underlying relation between
features and target. Confirmed performance degradation requires outcome
evidence, not drift heuristics alone.

**52. What does a Kolmogorov–Smirnov test measure?**

It compares empirical cumulative distributions using the maximum absolute
difference. Interpret both effect size and p-value, and consider sample size,
ties and multiple comparisons.

**53. What is Population Stability Index?**

PSI compares reference vs incoming proportions using fixed reference bins:
sum of (q-p) times log(q/p). Handle zeros, outliers and missingness consistently.
Thresholds are workload policies, not universal laws.

**54. What is Jensen–Shannon divergence?**

A symmetric distribution discrepancy based on the average of KL divergences
to the mixture distribution. Handle category unions/zero values correctly
and distinguish a divergence from its square-root distance.

**55. Why enforce minimum samples and effect sizes?**

A tiny sample yields unreliable inference and a large sample can make
trivially small shifts statistically significant. Record an insufficient
state and consider operational importance, threshold and multiple-testing
effects.

**56. Why isn't every drift event a retraining trigger?**

A distribution change can be benign; retraining without suitable new labels
may worsen the model or contaminate the evaluation. Use review, verified
labeled data, bounded repeated triggers and the same candidate approval flow.

## Governance, security and engineering evidence

**57. How do RBAC and audit logs differ?**

RBAC determines whether an identified role may perform an action. Audit
records document what was attempted or changed and why. UI-hidden controls
are not access control and a local audit database isn't tamper-proof.

**58. Why prohibit arbitrary model uploads and only load trusted artifacts?**

Pickle/joblib-like formats may execute code on load. Restrict registration
to trusted internally emitted artifacts and validate path and checksum.
If external sharing is needed, establish secure serialization, trust and
isolation rather than relying on the file extension.

**59. What does Docker and CI add?**

Docker provides a repeatable packaged environment with a non-root runtime
and persistent volume; CI automatically exercises code checks, tests, builds
and tracked security findings on a clean machine. Neither proves production
scalability, and a configured CI file isn't an executed passing workflow.

**60. How would you present this project to an interviewer?**

Demonstrate a real dataset version/training/evaluation, intentionally block
an unsuitable candidate, approve and deploy a suitable exact version, make
real predictions, show measured drift/feedback/retraining and safely roll
back. Share measured tests/benchmark results and tradeoffs including failures
and limits. Explain which code you own and which MLflow/scikit-learn features
you use. Never present prototype numbers or synthetic model performance as
real commercial results.
