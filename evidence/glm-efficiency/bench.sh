#!/usr/bin/env bash
# Run at the repository root on macOS. Keep the output outside this checkout.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=fc0473c5fc5d584a59c9e01ce024b252b2ac4414
candidate=068f03739c234aa3bb3288a76372383c1b61bb10
mode=${1:?choose build, measure, references or whole}
out=${2:?give an absolute scratch path}
[[ "$out" = /* && "$out" != / ]]
e="$PWD/evidence/glm-efficiency"
a="$PWD/evidence/afni-reml"
python=${PYTHON:-python3}
order=(1:before 1:after 2:after 2:before 3:before 3:after)

build() {
    local side=$1 revision=$2 src="$out/$1/src" bin="$out/$1/bin"
    mkdir -p "$src" "$bin"
    git archive "$revision" Cargo.toml Cargo.lock crates | tar xf - -C "$src"
    git show "$candidate:crates/fmri-reg/examples/glm_probe.rs" > "$src/crates/fmri-reg/examples/glm_probe.rs"
    cp "$e/transpose.rs" "$src/crates/fmri-reg/examples/"
    cp "$e/selected_setup.rs" "$src/crates/fmrimod/examples/"
    (
        cd "$src"
        # Git archives retain commit times. A target shared across archives
        # could silently reuse an older binary for a different source tree.
        export CARGO_TARGET_DIR="$out/$side/target"
        examples=(afni_reml glm_probe stream_reml repeat_contrasts transpose algebra_gls)
        args=()
        for name in "${examples[@]}"; do args+=(--example "$name"); done
        cargo build --locked --release -p fmri-reg --all-features "${args[@]}"
        for name in "${examples[@]}"; do cp "$CARGO_TARGET_DIR/release/examples/$name" "$bin/"; done
        cargo build --locked --release -p fmrimod --example selected_setup
        cp "$CARGO_TARGET_DIR/release/examples/selected_setup" "$bin/"
        # Count design decompositions only in an independent, untimed run.
        "$python" - <<'PY'
from pathlib import Path
for name, needle, kind in [('fmri-reg/src/lib.rs', '    let svd = checked_svd(design)?;', 'fit'),
                           ('fmri-noise/src/selected_estimation.rs', '        let svd = ', 'correction')]:
    p = Path('crates') / name
    s = p.read_text()
    assert s.count(needle) == 1
    p.write_text(s.replace(needle, '    eprintln!("design-svd '+kind+'");\n'+needle))
PY
        cargo build --locked --release -p fmrimod --example selected_setup
        "$CARGO_TARGET_DIR/release/examples/selected_setup" > "$out/$side-count-values.jsonl" 2> "$out/$side-counts.txt"
    )
    for file in crates/fmri-reg/src/lib.rs crates/fmri-noise/src/selected_estimation.rs; do
        git show "$revision:$file" > "$src/$file"
    done
    (cd "$bin"; shasum -a 256 ./* > ../binaries.sha256)
}

before="$out/before/bin"
after="$out/after/bin"
case "$mode" in
build)
    mkdir "$out"
    build before "$base"
    build after "$candidate"
    for name in glm_probe afni_reml selected_setup transpose; do
        if cmp -s "$before/$name" "$after/$name"; then
            echo "Unexpected identical $name binaries" >&2
            exit 1
        fi
    done
    ;;
measure)
    for be in portable accelerate; do
        for pair in "${order[@]}"; do
            rev=${pair#*:}
            rep=${pair%:*}
            d="$out/micro-$be-$rev-$rep"
            /usr/bin/time -l "$out/$rev/bin/glm_probe" "$be" "$d.bin" > "$d.jsonl" 2> "$d.time"
        done
    done
    for pair in "${order[@]}"; do
        rev=${pair#*:}
        rep=${pair%:*}
        "$out/$rev/bin/selected_setup" > "$out/session-$rev-$rep.jsonl" 2> "$out/session-$rev-$rep.log"
        "$out/$rev/bin/transpose" > "$out/project-$rev-$rep.jsonl"
    done
    "$python" "$e/collect.py" "$out"
    ;;
references)
    for side in before after; do
        src="$out/$side/src"
        dest="$src/evidence/regression/algebra"
        mkdir -p "$dest"
        for be in portable accelerate; do
            FMRIREG_BACKEND=$be "$out/$side/bin/algebra_gls" --stress-product > "$dest/inplace-cancellation-$be.json"
            FMRIREG_BACKEND=$be "$out/$side/bin/algebra_gls" --stress-composition > "$dest/composition-$be.json"
        done
        "$python" "$src/crates/fmri-reg/scripts/qualify_algebra.py" > "$out/$side-algebra.log"
    done
    "$python" "$a/qualification/check.py" "$after/afni_reml" > "$out/dense.json"
    "$python" "$a/afni_baseline.py" --release AFNI_26.3.16 --afni-bin "$AFNI_BIN" --rust "$after/afni_reml" "$out/smoke"
    "$python" "$a/real_replay.py" --afni-bin "$AFNI_BIN" --rust "$after/afni_reml" "$STAGED" "$out/bart"
    ;;
whole)
    for side in before after; do
        "$python" "$a/benchmark.py" --afni-bin "$AFNI_BIN" --rust "$out/$side/bin/afni_reml" \
            --voxels 50000 --workers 8 --block 1024 --drop-diagnostics "$out/$side-afni"
    done
    "$python" "$e/paired.py" "$out/after-afni" "$before/afni_reml" "$after/afni_reml" > "$out/paired.json"
    "$python" "$a/compare_paths.py" "$out/after-afni" "$after/afni_reml" "$after/stream_reml" \
        "$before/repeat_contrasts" "$after/repeat_contrasts" > "$out/paths.json"
    cp "$a/qualification/peer.py" "$out/peer.py"
    "$python" "$out/peer.py" > "$out/peer.json"
    ;;
*) echo "Unknown step $mode" >&2; exit 2 ;;
esac
