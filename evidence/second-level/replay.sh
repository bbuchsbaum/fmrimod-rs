#!/usr/bin/env bash
# Recompute SL1 decisions from a clean export. No source data writes.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}
base=evidence/second-level
# Early manifests refer to the source at each original checkpoint.
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  "$PY" - <<'PY'
import hashlib, subprocess
for directory, revision in [
    ("baseline","42022c3"),("native","a7c9956"),("reml","7c7c9f8"),
    ("development","09c7bf4"),("robust","260d4f2"),("repeated","562b752"),
    ("parallel","b586e14")]:
    def blob(name):
        return subprocess.check_output(["git","show",revision+":"+name])
    root="evidence/second-level/"+directory+"/"
    entries=blob(root+"SHA256SUMS").decode().splitlines()
    for entry in entries:
        sha,name=entry.split("  ",1)
        if directory=="native":
            name=root+name
        if hashlib.sha256(blob(name)).hexdigest()!=sha:
            raise ValueError((directory,revision,name))
    print(directory,revision,len(entries),"verified")
PY
fi
"$PY" "$base/compat/verify.py"
for file in qualification/RESULTS.sha256 whole-brain/SHA256SUMS; do
  shasum -a 256 -c "$base/$file" >/dev/null
done
"$PY" "$base/native/check.py" "$base/native/results"
"$PY" "$base/parallel/check.py"
"$PY" "$base/whole-brain/audit.py"
for stage in development robust repeated; do
  Rscript --vanilla "$base/$stage/check.R"
done
Rscript --vanilla "$base/qualification/audit.R"
if [[ ${1:-} == --raw ]]; then
  : "${SLROOT:?Set SLROOT to the original SL1 archive parent containing evaluation, cost and public}"
  : "${FSLDIR:?Set FSLDIR for the native module import}"
  manifest="$PWD/$base/qualification/raw.sha256"
  (cd "$SLROOT/evaluation" && shasum -a 256 -c "$manifest" >/dev/null)
  export SLBIN="$PWD/target/release/examples"
  export PYTHONPATH="$PWD/$base/native:$PWD/$base/robust:$PWD/$base/development:$PWD/$base/qualification:$PWD/$base/whole-brain"
  out=$(mktemp -d)
  "$PY" "$base/qualification/score.py" "$out"
  "$PY" "$base/whole-brain/report.py" "$out"
  for name in scores.json native.json raw.sha256; do
    cmp "$out/$name" "$base/qualification/$name"
  done
  for name in memory.json summary.json cost-raw.json public-raw.json; do
    cmp "$out/$name" "$base/whole-brain/$name"
  done
  echo "Raw replay reproduced the archived reports in $out"
elif [[ $# != 0 ]]; then
  echo 'Usage: replay.sh [--raw]' >&2
  exit 2
fi
echo "PASS SL1"
