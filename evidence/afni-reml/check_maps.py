#!/usr/bin/env python3
"""Inspect Rust map geometry and independently compare effects and t values."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from afni_baseline import TOL, digest


def verify(smoke, maps):
    source = nib.load(smoke / "input.nii")
    afni = nib.load(smoke / "adaptive.nii")
    bricks = json.loads((smoke / "receipt.json").read_text())["output_labels"]["adaptive"]
    reference_values = afni.get_fdata().reshape((*source.shape[:3], -1), order="F")
    checks = {}
    for file, label in [("effect.nii", "difference#0_Coef"), ("t.nii", "difference#0_Tstat"),
                        ("valid.nii", None)]:
        image = nib.load(maps / file)
        assert image.shape == source.shape[:3]
        np.testing.assert_allclose(image.affine, source.affine, atol=1e-6)
        actual = image.get_fdata()
        expected = reference_values[..., bricks.index(label)] if label else np.ones(image.shape)
        np.testing.assert_allclose(actual, expected, **TOL)
        checks[file] = dict(max_abs_error=float(np.max(np.abs(actual - expected))),
                            shape=list(image.shape), sha256=digest(maps / file))
    return dict(checks=checks, input_sha256=digest(smoke / "input.nii"),
                provider_bucket_sha256=digest(smoke / "adaptive.nii"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("smoke", type=Path)
    cli.add_argument("maps", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.smoke, args.maps), indent=2))
