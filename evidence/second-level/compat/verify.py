"""Reconstruct locked SL1 inputs and optionally refit all frozen draws."""

import subprocess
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


def sl1_sources():
    # Reconstruct the original group and first-level files without modifying the checkout.
    # Reverse the SL2, module-repairs and GLM changes separately. Hash each
    # reconstructed file against the original SL1 manifest below.
    names = (
        "crates/fmri-group/src/lib.rs",
        "crates/fmri-group/src/meta_regression.rs",
        "crates/fmri-group/src/resampling.rs",
        "crates/fmri-noise/src/ar.rs",
        "crates/fmri-noise/src/correction.rs",
        "crates/fmri-noise/src/extensions.rs",
        "crates/fmri-noise/src/lib.rs",
        "crates/fmri-noise/src/selected.rs",
        "crates/fmri-noise/src/selected_estimation.rs",
        "crates/fmri-noise/src/stationary_arma.rs",
        "crates/fmri-reg/src/backend.rs",
        "crates/fmri-reg/src/finite.rs",
        "crates/fmri-reg/src/lib.rs",
        "crates/fmri-reg/src/output.rs",
        "crates/fmri-reg/src/reml.rs",
        "crates/fmri-reg/src/reml_band.rs",
        "crates/fmri-reg/src/selected_estimation.rs",
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            out = Path(tmp) / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(Path(name).read_bytes())
        subprocess.run(
            [
                "git",
                "apply",
                "--reverse",
                "--unidiff-zero",
                HERE / "sl2/baseline.patch",
                HERE / "compat/module-repairs.patch",
                HERE / "compat/glm.patch",
            ],
            cwd=tmp,
            check=True,
        )
        return {name: (Path(tmp) / name).read_bytes() for name in names}


def check_sources():
    checked = 0
    originals = sl1_sources()
    manifest = HERE / "qualification/SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        data = originals.pop(name) if name in originals else Path(name).read_bytes()
        if name == NAME:
            if data.count(NEW) != 1:
                raise ValueError("unexpected AR reset loop")
            # Reconstruct the exact pre-lint source in memory. The hash
            # still checks the entire file against the original lock.
            data = data.replace(NEW, OLD)
            checked += 1
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
    if originals or checked != 1:
        raise ValueError("missing restored source in manifest")
    print("PASS complete SL1 source lock after AR, SL2, module-repairs and GLM reconstruction")


def refit(*, compare_glm=False):
    import numpy as np
    import run

    original = run.ROOT / "evaluation"
    count = 0
    differences = {}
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
                        elif compare_glm and cell in ("ar30", "ar95") and field == "ar":
                            # Pre-conversion, double precision first-level estimates.
                            # Keep exact checks for all group inputs, fits and failures.
                            new, old = a[field], b[field]
                            np.testing.assert_allclose(
                                new, old, rtol=0, atol=1e-12, strict=True
                            )
                            differences[name] = float(np.nanmax(np.abs(new - old)))
                        else:
                            np.testing.assert_array_equal(
                                a[field], b[field], strict=True
                            )
            count += n
    if compare_glm:
        if len(differences) != 2 * len(run.ARMS):
            raise ValueError("incomplete first-level comparison")
        print("Maximum first-level absolute errors", differences)
    print("PASS", count, "cohort draws with identical group inputs and results")


if __name__ == "__main__":
    check_sources()
    if sys.argv[1:] == ["--refit"]:
        refit()
    elif sys.argv[1:] == ["--compare-glm"]:
        refit(compare_glm=True)
    elif sys.argv[1:]:
        raise SystemExit("expected --refit, --compare-glm or no arguments")
