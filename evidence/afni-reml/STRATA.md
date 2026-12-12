# Confirmatory single-contrast screen

Freeze before simulation. Use NumPy default_rng with SeedSequence([20261212,
phase, panel, stream]). Phase 0 is primary and phase 1 is held out for remedies.
Streams 0, 1 and 2 draw targets, pooled representatives and matched representatives.
Use 5,000 independent targets per panel and phase. Use retained-time stationary
Gaussian correlations, independent runs, marginal variance one, true slope zero
so rejection is measured directly under the null. Estimate the slope on sin(.071 t)
with separate run intercepts, zero-based original t, rank tolerance 1e-12,
two-sided Student t cutoff with retained n minus 3 df. Stage the same f32
observations for every method. Report individual tests without multiplicity correction.

Panels 0–5 use two 90-scan runs excluding multiples of 11 and 24–26, 91–92.
In order, (AR, MA) is (0,0), (.45,.25), (.70,-.20), (.80,.60), (.40,0), (.95,0).
Stress panels 6 and 7 use (.4,0) with two 20-scan runs excluding multiples of
11, or two 90-scan runs retaining t mod 5 in {0,1}. Stress results are descriptive.

Pair known-covariance dense GLS, voxelwise exact stationary Grid 3 (AR 0–.8,
MA ±.8, nonnegative lag one), and Rust selected shared AR(1), global lag
budget 12, preserving gaps. Shared fits use 64 independent representatives,
16 per original mixture component (panels 0–3), or all 64 from the target
regime for matched fits. Redraw per target. Also apply the first pooled draw
to the whole panel as a separate conditional comparison. Report invalid fits
and both Wilson gates in ../inference-boundary/PROTOCOL.md. Never pool passes.

Require known covariance to pass before interpreting primary methods.
Check matched sets in all panels. For failed persistent REML panels with
at least 10% AR upper or absolute MA boundary hits, test exact Grid 3 with
both bounds .96 on fresh phase 1 targets. Compare with stock on the same
fresh targets. Require both Wilson gates and at most twice the paired
prepare + fit time with the same cache and one worker. Where low SE persists
without frequent boundary hits, evaluate bootstrap-t intervals repeating
selection. No remedy changes the production default in this study.
