#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=evidence/second-level/baseline
shasum -a 256 -c "$d/SHA256SUMS" > /dev/null
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
if [[ "$#" = 0 ]]; then
    Rscript --vanilla "$d/check.R" "$d"
    exit
fi
[[ "$#" = 1 && "$1" = --replay ]] || exit 2
out=$(mktemp -d)
echo "Fresh outputs in $out"
cargo build --locked --release -p fmri-group --example second_level_baseline --example repeated_calibration -j 6
bin="${CARGO_TARGET_DIR:-target}/release/examples"
"$bin/second_level_baseline" > "$out/fits.jsonl"
"$bin/repeated_calibration" 50 > "$out/visits.jsonl"
Rscript --vanilla "$d/check.R" "$out"
python3 "$d/compare.py" "$d" "$out"
