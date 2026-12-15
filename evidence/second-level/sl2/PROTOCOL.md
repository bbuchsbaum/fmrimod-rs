# SL2 follow-up to SL1 at d4ca82b

This is a new experiment. SL1 linked-null and the exploratory 2026121501
and 2026121502 streams are development only. They suggest an unweighted
mean removes the large location bias but leaves directional imbalance.

## Inference

Target the mean of iid participant effects. Simulate 30,000 independent
cohorts per arm (true mean 0 and +0.4) and design. One NumPy PCG64
stream per design and arm seeded by the first eight SHA-256 bytes of
SL2/evaluation/{design}/{arm} as a big endian integer. Use float32 inputs.
Independent Gaussian random effects b have variance 0.4. Conditional
measurement errors are independent centered Gaussian with variance v.

- linked30 and reverse30 assign v = 0.1 for positive b and 1.1 otherwise,
  or exchange these assignments.
- gradual30 uses 0.6 − 0.5 tanh(b / sqrt(0.4)).
- linked100 repeats linked30 with 100 people.
- clean30 uses independent uniform v on [0.1,1.1].
- estimated30 repeats linked30 with reported v multiplied by an
  independent chi-square draw with 20 df divided by 20.

Nominate the equal-participant mean and a Hall-style monotone transform of
its studentized pivot with t reference, using adjusted Fisher–Pearson
sample skewness g. Set a = g / (3 sqrt(n)) and
G(t) = t + a (t² + 1/2) + a² t³ / 3. Invert G at the two t critical
values for the interval. This is an approximate procedure. Compare
ordinary participant t, PM-mKH and REML-mKH on identical draws.
No adaptive choice by observed precision, skewness or voxel p-value.

Use SL1 calibration bands. Require Wilson 95% intervals inside 4–6%
for null rejection and 94–96% for coverage in each arm, counting
failures against delivery and coverage. Require at least 99.9% delivery.
Report directional null tails and flag any point outside 1.5–3.5%.
Report bias, mean width and power. Compare sensitivity only when both
methods pass calibration. Report paired differences and 95% intervals
without a superiority or noninferiority claim. Check independent R
formulas on the first 12 draws per arm per cell. No inference beyond
the simulated designs.

## Speed

Use the SL1 adjusted 100 × 200,000 image fixture and one compute worker.
Time the d4ca82b baseline, optimized PM-mKH, ordinary unweighted Rust
OLS and the locked SPM26 Octave adapter in rotation with one initial
and eight warm trials. Use the SL1 image-to-synced-output and process
tree measures and paired median ratios. Compare all effect, signed t
and two-sided p maps. Require identical PM arrays and evaluation counts,
OLS and SPM within 2e-6 absolute plus relative error. Report launch and
memory separately. Preserve the original SL1 data, hashes and verdicts.
