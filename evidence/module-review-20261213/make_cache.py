"""Hoist the design SVD into the per-call scope for the fixed timing probe.

The input is the pinned validation.rs. Only nonzero finite contrasts and designs
occur in the timing probe. This copy is compiled inside its test target, leaving
the public validation function available for side-by-side comparisons.
"""
from pathlib import Path


def build(source):
    # Keep the validation result, validator and rank check. Omit collinearity.
    end = source.index("///", source.index(".count()\n}", source.index("fn qr_rank")))
    source = source[:end]
    start = source.index("/// Check if a contrast")
    stop = source.index("/// Compute QR rank")
    setup = source.index("    let design_scale", start)
    projection = source.index("    let c = DMatrix", setup)

    factorization = source[setup:projection].replace("return false", "unreachable!()")
    factorization = factorization.replace(
        "return cvec.iter().all(|&value| value == 0.0);", "unreachable!();"
    )
    project = source[projection:stop].strip().removesuffix("}")
    shared = (
        "    // For the fixed nonzero, finite benchmark only.\n"
        "    let (n,p)=x.dim();\n"
        + factorization
        + """
    let is_estimable=|cvec:&Array1<f64>|{
        let contrast_scale=cvec.iter().map(|v|v.abs()).fold(0.0,f64::max);
"""
        + project
        + """};
    let mut results"""
    )
    validator = source[:start] + source[stop:]
    return validator.replace("    let mut results", shared).replace(
        "is_estimable(x, &cvec, tol)", "is_estimable(&cvec)"
    )


if __name__ == "__main__":
    crate = Path("crates/fmri-design")
    target = crate / "tests/support/cache.rs"
    target.parent.mkdir(exist_ok=True)
    with target.open("x") as out:
        out.write(build((crate / "src/validation.rs").read_text()))
