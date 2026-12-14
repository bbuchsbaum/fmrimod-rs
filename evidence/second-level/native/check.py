"""Audit delivered endpoints, tails and subject-order checks from a saved run."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm, t

root = Path(sys.argv[1])
cases = json.loads((root / "runs.json").read_text())
expected = {
    ("mean", "equal"),
    ("adj", "equal"),
    ("diff", "equal"),
    ("diff", "permuted"),
    ("mean", "unequal"),
}
if len(cases) != 5 or {(r["design"], r["variant"]) for r in cases} != expected:
    raise ValueError("incomplete scenarios")
outputs = {}
for case in cases:
    design, variant = case["design"], case["variant"]
    df = {"mean": 15, "adj": 13, "diff": 14}[design]
    if case["df"] != df or case["voxels"] != 216 or case["n"] != 16:
        raise ValueError("input dimensions")
    for method in ("spm", "flame1", "flame12", "mema"):
        a = np.loadtxt(root / f"{design}-{variant}-{method}.txt")
        if a.shape != (216, 3) or not np.isfinite(a).all():
            raise ValueError("incomplete native results")
        stat = np.abs(a[:, 1])
        tail = norm.sf(stat) if method.startswith("flame") else t.sf(stat, df)
        np.testing.assert_allclose(a[:, 2], 2 * tail, rtol=1e-9, atol=1e-12)
        outputs[design, variant, method] = a
for method in ("spm", "flame1", "mema"):
    x = outputs["diff", "equal", method]
    y = outputs["diff", "permuted", method]
    np.testing.assert_allclose(x, y * [-1, -1, 1], rtol=0, atol=2e-5)
np.testing.assert_array_equal(
    outputs["mean", "equal", "spm"], outputs["mean", "unequal", "spm"]
)
for method in ("flame1", "mema"):
    if (
        np.max(
            abs(
                outputs["mean", "equal", method][:, 0]
                - outputs["mean", "unequal", method][:, 0]
            )
        )
        < 0.01
    ):
        raise ValueError("precision change ignored")
print(
    "PASS 5 native fixtures, 20 outputs, 4320 voxel results, signed reorder and unequal precision"
)
