# Statistical drift detection

Compare a frozen reference distribution tied to the trained model/dataset
against an explicitly defined incoming monitoring window. Never interpret the
output as evidence of model failure without suitable labels.

## Numerical

For empirical CDFs F and G, the two-sample Kolmogorov–Smirnov statistic is
`D = sup_x |F(x) - G(x)|`. It reports distribution discrepancy; its p-value
depends heavily on sample size and assumptions. Ties and multiple simultaneous
features deserve caution.

Population Stability Index compares reference proportions p and observed q
over stable bins: `PSI = sum((q-p)*log(q/p))`. Reuse reference bin edges for
incoming data, handle outside-range values, smooth zero proportions, and
retain non-finite/missingness indicators rather than silently dropping change.

## Categorical

Jensen–Shannon divergence uses the mixture `m=(p+q)/2` and
`JS=(KL(p||m)+KL(q||m))/2`. Include the union of known categories, account for
new and missing categories and handle zero frequencies safely. Some libraries
return the square root (distance), not divergence; document and test the
actual statistic and units.

## Operational interpretation

In this implementation, **numerical KS uses ordinal quantized reference
bins**, not raw retained features. Report its p-values as approximate for
tied/discretized observations; numeric feature tests use Bonferroni-adjusted
p-values and an effect-size threshold, with PSI as a complementary measure.
Categorical JSD uses indexed labels and an unseen/other bucket. If a reference
already merges high-cardinality labels into an other bin, the exact novel
category rate cannot be recovered. Prediction and confidence shifts compare
adjacent windows for the same model version. The default minimum sample size
is 30 and may be configured within supported policy bounds.

A feature reports no significant/meaningful observed shift, shift worth
review, or insufficient evidence based on minimum sample criteria and the
implemented thresholds. Distinguish data drift, prediction drift and
label-backed accuracy degradation. Concept drift requires observations of
changed feature-to-target relationship, not simply an input distribution
change.

For a controlled benchmark, generate no-change, numerical-location/scale,
categorical, missingness and combined scenarios with fixed seeds. Report the
sample size, threshold, false positive rate, detection rate and limitations.
Do not tune thresholds on the same scenario set used to report general
performance. See [benchmarking](benchmarking.md).
