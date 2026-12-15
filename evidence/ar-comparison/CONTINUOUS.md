# How much does estimation depend on neighboring voxels?

This extension follows the first 40 s results. The discrete simulated
regions may favor learning a small set of shapes. Test continuously
varying stationary AR(6), and measure the cost of borrowing across
dissimilar neighbors. Keep the [candidate](CANDIDATE.md) and all 16
comparators unchanged. The new analysis is exploratory.

## Paired intervention

Generate 1,000 independent pairs using [continuous_data.py](continuous_data.py)
with seed 5131520, stream 2, indices 0–999. Stream 1 is reserved for
verification. Each pair uses a common irregular event design at TR
1.5 s, 180 scans, 21 by 21 by 3 voxels at 2.5 mm, spatially correlated
innovations, random baseline, temporal drift and no effect of interest.

1. Smooth six independent Gaussian fields using a Gaussian kernel of
   standard deviation two voxels, padded to keep identical marginal
   variance even at edges. Transform each field to a bounded partial
   autocorrelation. Use the Levinson recursion to compute the stationary
   AR(6) process, including the startup observations. Check the complete
   series against a separate [R covariance calculation](continuous.R) using
   ARMAacf and dense Cholesky.
2. Select 54 target voxels at random. Permute the six-parameter vectors
   among **all other voxels**. Keep every innovation, baseline, design
   coefficient and scale in place. The global distribution of parameters
   is identical. The observed time series and AR coefficients at targets
   must agree exactly between layouts. The surrounding time series change.
3. [Run](continuous.py) each estimator on both images using the same target
   coordinates. The design, images and mask enter the estimators, without
   AR parameters or information about the permutation.

For each layout, assess autocorrelation MSE over lags 1–24 and coefficient
MSE for the implied order-six predictor. Compare excess one-step error
at orders six and twelve with the optimal predictor at each order.
Also record availability, autocorrelation MSE counting missing values
as unit loss and pointwise null rejection among returned intervals.
No nominal interval recommendation follows.

Average target differences inside each independent pair, then report
descriptive paired 95% intervals over the 1,000 pairs. For the change from
smooth to permuted, require the same contributing locations in both maps.
Voxelwise AR(6) and stationary voxelwise ARMA searches are negative
controls. Their results should remain the same for fixed target data.
Clustering and whole-field estimation can change even without a spatial
kernel. This experiment isolates the influence of other voxels. It
does not attribute the entire change to spatial smoothing.
