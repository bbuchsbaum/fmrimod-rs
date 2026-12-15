# fmri-data

Typed observation and feature axes, spatial identities, annotated assays,
row/feature selections, and bounded readers. Rust imports use `fmri_data`.

`FmriFrame` binds identities and assays; `NumericBlock` carries numeric data at
reader boundaries. This foundational crate does not depend on a fitting engine.
Group and first-level adapters perform their own model-specific admission checks.

Default builds support the in-memory/file-source data contracts. Enable `nifti`
for NIfTI ingress. See the [capability matrix](../../docs/CAPABILITIES.md) and
[session/ingress guide](../fmrimod/SESSIONS.md).

A nonempty compressed NIfTI read checks the gzip member's checksum and
length before returning any values. It rejects extra decompressed bytes in
that member. Use `with_sha256` with a trusted digest to require the exact
file, including any bytes beyond the first member.

File-backed f64 reads coalesce runs of adjacent rows in caller order. Check
`ArrayReader::estimate` when setting a tight budget. A gapped read reserves
up to 64 KiB for the longest contiguous run, in addition to the output.

```sh
cargo test -p fmri-data --all-features
```

License: GPL-3.0-or-later; the license text is included here.
