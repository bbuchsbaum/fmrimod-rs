# Pointwise calibration after fitting the noise model

Start from fc0473c. Reuse the six primary designs/noise pairs and two stress
panels in [STRATA](../STRATA.md). Use a new SeedSequence with entropy
[12122026, panel, stream]. Streams 0, 1, 2, 3 are targets, shared training,
matched nulls and bootstrap innovations. Use independent Gaussian time series
and the original covariance on retained rows, 5,000 targets per panel.
Stream 3 uses a separate bank per design, fixed across its targets. Report
bootstrap coverage conditional on that numerical integration bank. The first
three streams redraw per target. Preserve all failures in the denominator.

* Require known covariance to pass before interpreting primary intervals.
* Fit shared AR(1) on a disjoint, freshly drawn mixed pool of 64 as before.
  Freeze the resulting model and use 39 additional independent, target-matched
  null series to calibrate the target's absolute studentized contrast.
* Use stationary Grid 3 (.80 bounds) voxelwise REML. Refit the entire search
  on each of those same 39 null series. Compare both methods with their
  usual residual-df Student tests on identical targets. No controls are
  permitted to have contributed to the shared filter.
* With no external nulls, evaluate voxelwise REML with a wider, denser
  stationary search. Use the exhaustive nonnegative lag-one subset of
  AR = 0:.1:.7, .75, .80, .85, .90, .925, .95, .975, .99 and
  MA = -.8:.2:.8. Compare Student with a parametric bootstrap-t using 1999
  independent standard normal innovation columns, colored at the selected
  pair. Repeat the full search for each draw. Cache this distribution per
  fitted pair for this design, contrast, search and innovation bank only.
  The generating pair is never an input to this procedure.

For m nulls sort absolute t statistics, use rank ceil(.95 (m+1)), and
compute p as (1 + number at least as extreme)/(m+1). Test slope zero.
Record mean half-width, bias, SD, mean model SE, rejection, delivery,
coverage and joint success. No dropping failed references. Use the existing
[per-panel Wilson and delivery gates](../../inference-boundary/PROTOCOL.md)
without averaging passes. Report computational costs separately. These
opt-in methods entail extra fits. No default or performance-parity claim.

Add descriptive block (panel 8) and event (9) checks with the same two
90-scan runs, censoring as primary, ARMA(.80,.60), and true slope .5.
Convolve 15-on/15-off boxes or impulses at run offsets 4, 15, 29, 38, 55,
68, 78 with a unit-peak gamma kernel t^5 exp(-t) at t=0..24, resetting
at each run, then normalize each predictor to unit peak before censoring.
Also deliberately use white nulls for AR(.95) (panel 10) to measure
sensitivity to unmatched controls. All stress panels are descriptive.
