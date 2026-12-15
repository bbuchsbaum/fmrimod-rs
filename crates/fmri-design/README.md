# fmri-design

Experimental design matrices, event and sampled-feature regressors, nuisance
terms, contrasts and design diagnostics. Rust imports use `fmri_design`.

This crate contains the dataframe/formula frontend and depends on Polars. It is
optional in `fmrimod`: enable `formula` when those interfaces are needed. The
borrowed-event first-level path in `fmrimod` does not require this dependency.

```sh
cargo run -p fmrimod --features formula --example complete_first_level
cargo test -p fmri-design
```

Optional features are `visualization` and `parallel`; neither is enabled by default.
See [current design contracts](../../docs/HRF_DESIGN_AUDIT.md), the
[capability matrix](../../docs/CAPABILITIES.md), and the [workspace guide](../../README.md).
Historical porting notes are kept under [docs/history](../../docs/history/README.md).
License: MIT OR Apache-2.0; both license texts are included here.


## Trial splits and fitted bases

`CVIterator` splits aligned event series by trial position. Supply the same
trial order and count for every series. Unequal counts are rejected. Custom
folds can omit trials but require nonempty, disjoint training and test sets
with unique, in-range indices. The direct event matrices sum coincident
contributions within each column, including repeated events of one level.
For variable and factor events that meet at a shared edge, the acquisition
center determines which block applies. A sample exactly on the edge belongs
to the starting block.

For orthogonal `PolynomialBasis`, first evaluate the training rows, then reuse
the fitted instance for prediction. A new training fold needs a fresh instance.
Cloning a fitted instance preserves its transformation. Raw powers do not
require training.

## Formula construction

The formula event-model builder accepts existing event columns, plain
interactions, named HRFs on complete terms, and explicitly named covariates.
It rejects transformations it cannot apply, including formula polynomial,
spline, scale, @ expansion, trialwise, and custom term options. For transformed
columns, build the explicit basis, event and nuisance matrices. The syntax parser
can inspect a wider set of expressions.

Formula-context filters accept exact quoted condition equality or inequality
and single-variable numeric comparisons using strict less-than or greater-than
operators. Contrast filters use the condition-name regex and substring contract.
