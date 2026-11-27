# Group estimate bundle

This is the explicit interchange profile for one scalar first-level estimand per independent subject, not a general `FmriFrame` export. Axis annotations, arbitrary assays, metadata, and source descriptors are intentionally excluded.

A new bundle directory has fixed names: `effects.f64`, optional `variances.f64`, and `manifest.json` written last. Missing manifest means incomplete output. The manifest is `format: "fmri-group-estimate"`, a format version, shape `[subjects, features]`, fixed payload checksums, subject identity, estimand, exact Index or Volume space/order/support, fit receipts, variance origin/df/approximation, and admission. Unknown versions and fields are rejected.

## Versions and fit identity

Version 1 carries descriptive fit receipts. Version 2 adds structured first-level
provenance to each receipt. The fitted estimand ID and estimated variance degrees of
freedom must agree with the cohort metadata. It records the nonzero weights and fitted design-column
IDs, units and coding, the named estimand semantics and model ID when supplied,
original observation IDs, original run lengths when supplied, retained fit and
noise rows when applicable, gap policy, rank tolerance, backend, rank and residual
degrees of freedom. The source version is a caller label. A verified source
SHA-256 is a separate optional field and comes from a successful fingerprinted
file read. Noise configuration and diagnostics remain in the descriptive receipt.

Writers emit version 1 for legacy cohorts and version 2 for fully bound cohorts.
Current readers accept both versions. Version 1 readers require an upgrade for
new bound cohorts. A version 2 cohort requires compatible contrast definitions.
Differing nonzero weights or column coding require explicit equivalence evidence.
Matching weights allow design columns to be reordered.

Payloads are IEEE-754 f64, little-endian, feature-major: each feature holds all subjects contiguously. Their logical shape remains `[subjects, features]`. Values preserve bit patterns: zero is real; unavailable/nonfinite cells are unchanged. The profile does not invent variances or reinterpret fitting validity.

Writers take contiguous `[subjects, block_features]` blocks and reject gaps, reordering, shape errors, omitted uncertainty, and blocks over budget. They flush and sync payloads, then write/sync a temporary manifest and publish it with a no-clobber hard link only after all features. Readers use an opened regular-file descriptor, cap manifest input, and verify exact payload length and SHA-256 using one reusable hash chunk no larger than 64 KiB, then use validated constructors. Input files must remain immutable while file-backed cohort sources are used.
