# Sensitivity when the spectrum is uncertain

The primary study found that one ARMA shape cannot adequately represent
some mixtures on a slow design. This is a **new exploratory comparator**
proposed after that finding. It leaves the frozen method and confirmation
decisions intact. Fix the family, mixture weights and seeds here before
drawing new outcomes. The question is whether protection over a finite
list of possible spectra is affordable in interval width and power.

Use the 19 shapes in [finite.py](finite.py), chosen to span the mechanisms
already examined. Fix a uniform mixture, a 5% weight on the likelihood ratio
and a 5% nominal test. The trials in TESTS are 18 new cells of 20,000
independent Gaussian draws each. Use PCG64 with [3602131, design index,
cell within design] using zero-based ordering. Reuse the three specified
primary or stress designs. Three generating shapes are omitted from the
library on purpose. Do not adapt the library to outcomes. Report all cells,
including those with broad intervals. The width comparator is the oracle
width with known true residual SD and a Student cutoff. Also report the
ordinary hull without allocation and power at 2.8 oracle SD. This method
produces a confidence set without a unique SE, so it cannot clear the
primary SE gate. It is a research sensitivity analysis only.

## Why the lower bound holds

For fixed full-rank X let Q have orthonormal columns spanning the residual
space of dimension d. Under candidate i, the coordinates Q'y are centered
normal with covariance proportional to B_i = Q' V_i Q. Integrating the
Gaussian radial density on a ray gives the following density of the unit
direction u relative to the uniform sphere.

    L_i(u) = |B_i|^(-1/2) (u' B_i^(-1) u)^(-d/2)

Restricted profile likelihood ratios equal ratios of these densities.
The determinant identity follows by taking the Schur complement in the
orthonormal basis formed from X and Q. The profiled residual quadratic
is (Q'y)' B_i^(-1) (Q'y). The code checks the two routes independently.

Under i, the mean of L_mix/L_i is one. Assign conditional test size

    a_i = min(1, 0.05 * (0.95 + 0.05 * L_mix/L_i)).

If a_i equals one, omit candidate i. Otherwise take its known-shape GLS
interval with residual-df Student cutoff at two-sided level a_i. Take
the smallest closed interval containing all retained intervals. At least
one candidate has likelihood at least the mixture likelihood.

When i is true, the true GLS Student pivot is independent of u. Indeed u
is a deterministic transform of the direction of whitened Gaussian error
in the residual space. Both the fitted Gaussian coordinate and residual
length are independent of that direction. Thus the true candidate's
unconditional exclusion probability, counting omission as exclusion, is
E_i a_i at most 0.05. Taking the hull can only increase coverage. This
argument holds pointwise over the fixed list. It assumes a correctly
specified common mean and Gaussian noise with one of the listed shapes,
up to a positive scale. It provides no bound for intervening shapes,
a list chosen from outcomes, an unknown HRF or spatial multiplicity.

The argument uses the mean-one likelihood-ratio principle discussed in
[Wasserman, Ramdas and Balakrishnan](https://pmc.ncbi.nlm.nih.gov/articles/PMC7382245/).
The allocation and residual-direction derivation above specify this
experiment. The paper is not evidence for the resulting fMRI intervals.
