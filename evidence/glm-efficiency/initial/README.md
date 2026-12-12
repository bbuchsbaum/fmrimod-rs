# Initial GLM comparison

These are the unmodified measurements and checks from [472f6f0](https://github.com/bbuchsbaum/fmrimod-rs/tree/472f6f05d9f9db3483b04b2150d21181f6e7c121/evidence/glm-efficiency)
for computational revision `068f037`. Paths in the original ledger are
relative to that revision of the evidence tree. Run its original verifier
in an archive of `472f6f0` to check those paths.

An additional 1,024-row, rank-512 Walsh test showed that accumulating
a matrix product directly into the observed values lost a unit residual.
The final implementation computes predictions separately in a 64-row buffer.
Use [the corrected comparison](../README.md) for the current implementation,
allocation limits and decisions.
