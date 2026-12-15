"""Audit the post-lock lint-only loop and optionally refit all frozen draws."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]
NAME = "crates/fmri-noise/src/lib.rs"
OLD = b"""            for t in start..start + len {
                if self.resets[t] {"""
NEW = b"""            for (offset, &reset) in self.resets[start..start + len].iter().enumerate() {
                let t = start + offset;
                if reset {"""


def check_sources():
    checked = 0
    manifest = HERE / "qualification/SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        data = Path(name).read_bytes()
        if name == NAME:
            if data.count(NEW) != 1:
                raise ValueError("unexpected AR reset loop")
            # Reconstruct the exact pre-lint source in memory. The hash
            # still checks the entire file against the original lock.
            data = data.replace(NEW, OLD)
            checked += 1
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
    if checked != 1:
        raise ValueError("missing AR source in manifest")
    print("PASS complete SL1 source lock with one verified reset-loop substitution")


def refit():
    import numpy as np
    import run

    original = run.ROOT / "evaluation"
    count = 0
    for cell in run.PRIMARY + run.STRESS:
        n = 10000 if cell in run.PRIMARY else 1000
        for arm in run.ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                run.inputs(folder, "evaluation", cell, arm, n)
                name = f"{cell}-{arm}.npz"
                with np.load(folder / name) as a, np.load(original / name) as b:
                    if set(a.files) != set(b.files):
                        raise ValueError(name)
                    for field in a.files:
                        if field == "receipt":

                            def discrete(value):
                                rec = json.loads(str(value))
                                for item in rec.values():
                                    del item["seconds"]
                                return rec

                            if discrete(a[field]) != discrete(b[field]):
                                raise ValueError((name, field))
                        else:
                            np.testing.assert_array_equal(
                                a[field], b[field], strict=True
                            )
            count += n
    print(
        "PASS",
        count,
        "cohort draws with identical inputs and delivered numerical results",
    )


if __name__ == "__main__":
    check_sources()
    if sys.argv[1:] == ["--refit"]:
        refit()
    elif sys.argv[1:]:
        raise SystemExit("expected --refit or no arguments")
