#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
repo=$PWD
if [[ $# -eq 0 ]]; then
    set -- c16c254873c9dbf702b1ce98122863329bc78c80 443b97222ae3366414093d8d9e1e6bce6690d655
fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="$repo/target/review-bench"
for revision in "$@"; do
    sha=$(git rev-parse --verify "$revision^{commit}")
    dir=$(mktemp -d)
    echo "Measuring $sha"
    git archive "$sha" | tar xf - -C "$dir"
    cp evidence/module-review-20261213/data_speed.rs "$dir/crates/fmri-data/tests/module_timing.rs"
    cp evidence/module-repairs/design_speed.rs "$dir/crates/fmri-design/tests/module_timing.rs"
    {
        echo '#![allow(unused_imports, dead_code)]'
        sed '/^fn close/,$d' "$dir/crates/fmrimod/tests/compcor.rs"
        cat evidence/module-repairs/rank_speed.rs
    } > "$dir/crates/fmrimod/tests/module_timing.rs"
    (cd "$dir" && cargo test --locked --workspace --all-features --release -j 5 --test module_timing -- --test-threads=1 --nocapture)
    python3 -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$dir"
done
