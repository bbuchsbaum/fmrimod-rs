# Can shifting the training objective rescue the original slow contrast?

This is a separate **targeted sensitivity study**. The primary slow
results are known. Their fixed- and reduced-range intervals still cost
too much power there. In [development](weighting.py), emphasizing
the particular 40% mixture in training suggested a way to recover power,
with a risk of displacing the loss to other noise shapes. Never select
a weighting by looking at the voxel that will receive the interval.
Retain the primary decision and test this idea on independent draws.

## Focused width

Use the two original [primary designs and every noise case on each
one](panel.py), in the same order. Compare the fixed template with
60% or 45% maximum drift, changing only the training objective and
numerical training settings below. Keep every shape's constraint and
the [continuous-amplitude check](MATH.md). Add the exact 40% slow
shape as an explicit training constraint even if it is between knots.
The fitting basis stays unchanged. Use likelihood temperature one.
At z = q / t(.975,d), minimize the following weighted mean of
(H / (t(.975,d) s_i))² plus .001 times the sum of squared deviations
of z from 1. The weights are .20 on white, .15 on AR(.4), .05 on
AR(.95) and .60 on the original slow mixture. This deliberately
favors the original witness. Constrain each z to [.2,4] and the
training average tail to .048 per shape. Use direct Student CDFs
and analytic gradients for the final optimization. Use 4,096 draws
each for training and calibration, paired across ranges with
independent SeedSequence children of [4620050, design index, bank
index], banks 0 and 1. Keep δ = .0015.

Draw 40,000 new independent datasets per cell with PCG64 [4620051,
design index, law index], in blocks of 2,048. Include replays of
the original objective at each cap with [4620052, design index]
on those same outcomes. Use the same per-cell [decision rules](VALIDATION.md).
Check both co-primary cases and controls. Keep all failures, especially
above the assumed 45% cap. The reduced cap is a hypothetical restriction.
The external peripheral recordings do not establish it. Success at
the deliberately emphasized 40% shape is **not** evidence of success
over an entire family.

## Can one retain power throughout a range?

A limit at the 40% alternative alone would miss the cost at weaker
drift. To test the uniform claim, keep the original [invariant power
argument and scope](POWER.md). Only change the fractions of S(50)
in the alternative and the null. The complement is always S(3).
After exploratory calculations with seed families 4610034–35,
freeze the following three pairs. These are additional questions,
not revisions to the close first bound.

| Alternative | Null | K | Seed |
|---|---|---|---|
| 0% | 10% | 3.85 | [4620053,0] |
| 15% | 40% | 4.30 | [4620053,1] |
| 0% | 25% | 4.69 | [4620053,2] |

Use 2,000,000 independent directions per row. At sizes .05 and .07
evaluate the bound using **the same** K and sampled expectation.
One joint 99.9% one-sided Hoeffding guarantee across the three
expectations adds sqrt(log(3000)/(2n)) to each mean. Both sizes
share that same limit within a row. The second size allows the lower
edge of the 93–97% equivalence region. Compare each to the same
69.464684% criterion. A single violating pair rules out uniform power
and size over any family containing both shapes, within the stated
invariant class. This need not imply impossibility at the 40%
alternative itself. It also does not bound designs with more data,
different timing, or an informative independent measurement.
