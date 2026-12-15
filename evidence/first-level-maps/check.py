"""Stage the single-run fixture and independently verify the exported NIfTI maps."""
import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real-workflow"))
from check import independent_fit, sha256, RHO

AFFINE = np.array([[0, -2, 0, 15], [2.5, 0, 0, -20], [0, 0, 3, 4], [0, 0, 0, 1]])
COLUMNS = ["intercept", "go", "stop", "drift", "x", "y", "z", "rot_x", "rot_y", "rot_z"]
CONTRASTS = {
    "stop-minus-go": [0, -1, 1, 0, 0, 0, 0, 0, 0, 0],
    "go": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
}
TOLERANCES = {"design": 1e-12, "effect": 5e-10, "variance": 5e-10,
              "t": 5e-10, "variance_factor": 5e-10}


def prepare(stage, large):
    stage.mkdir()
    n = 240 if large else 24
    rows = np.arange(n)
    if large:
        dimensions = (64, 64, 32)
        y = np.random.default_rng(313).standard_normal((*dimensions, n), dtype=np.float32)
        support = np.arange(20480, 102400).tolist()
        name = "bold.nii.gz"
    else:
        dimensions = (2, 2, 1)
        y = np.zeros((*dimensions, n), dtype=np.float32)
        y[0, 1, 0, :] = ((rows * 7 % 29) - 14) / 8 + rows / 32
        y[1, 1, 0, :] = ((rows * 13 % 19) - 9) / 8 - rows / 64
        y[1, 0, 0, :] = 7  # outside analysis support
        support = [2, 0, 3]
        name = "bold.nii"
    bold = nib.Nifti1Image(y, AFFINE)
    bold.header.set_xyzt_units("mm", "sec")
    bold.header.set_zooms((2.5, 2., 3., 2.))
    nib.save(bold, stage / name)
    spec = {
        "image": name,
        "sha256": sha256(stage / name),
        "support": support,
        "tr": 2.,
        "events": [[-2., "GO"], [4., "STOP"], [12., "GO"], [16., "STOP"],
                   [24., "GO"], [32., "STOP"]],
        "retained": rows[rows != 5].tolist(),
        "motion": np.column_stack([
            ((rows * multiplier) % modulus) / modulus
            for multiplier, modulus in [(2, 7), (3, 11), (5, 13), (7, 17), (11, 19), (13, 23)]
        ]).tolist(),
    }
    (stage / "fixture.json").write_text(json.dumps(spec, indent=2) + "\n")


def verify(stage, out):
    fixture = stage / "fixture.json"
    spec = json.loads(fixture.read_text())
    original_path = stage / spec["image"]
    assert not original_path.exists(), "reuse must complete with the original path missing"
    # NIfTI file type is chosen from the filename, so let NiBabel read the
    # moved source by its header rather than restoring the original path.
    moved = original_path.with_suffix(".removed")
    assert sha256(moved) == spec["sha256"]
    source_map = nib.Nifti1Image.filespec_to_file_map(str(original_path))
    source_map["image"].filename = str(moved)
    image = nib.Nifti1Image.from_file_map(source_map)
    report = json.loads((out / "result.json").read_text())
    assert report["schema_version"] == 1
    assert report["execution_receipts"] == [[1, 1, 1, 0], [0, 0, 0, 1]]
    diagnostics = report["design_diagnostics"]
    assert diagnostics["rank"] == 10 and not diagnostics["provisional"]
    geometry = dict(diagnostics["variance_factors"])
    support = spec["support"]
    expected_support = np.zeros(4)
    expected_support[support] = 1
    expected_validity = np.array([0., 0., 1., 1.])
    errors = {}
    for (id, contrast), fit in zip(CONTRASTS.items(), report["maps"], strict=True):
        x, effect, variance, df = independent_fit(image, spec, support, np.asarray(contrast))
        assert x[0, 1] > 0, "the pre-scan event must contribute at the first scan"
        assert df == 13 and diagnostics["df"] == df
        assert fit["contrast"] == id and fit["columns"] == COLUMNS and fit["weights"] == contrast
        assert fit["statistic"] == "t" and fit["df"] == df and fit["rank"] == 10
        assert fit["model_generation"] == report["maps"][0]["model_generation"]
        assert fit["retained"] == spec["retained"] and fit["gaps"] == "Preserve"
        assert fit["run_lengths"] == [24] and fit["startup"] == "Stationary"
        assert fit["noise_coefficients"] == [[RHO]] and not fit["estimated_noise"]
        assert fit["verified_source_sha256"] == spec["sha256"]
        selected = np.asarray(spec["retained"])
        r = RHO ** np.abs(selected[:, None] - selected) / (1 - RHO**2)
        information = x[selected].T @ np.linalg.solve(r, x[selected])
        factor = contrast @ np.linalg.solve(information, contrast)
        variance = np.asarray(variance)
        effect = np.asarray(effect)
        t = np.full_like(effect, np.nan)
        np.divide(effect, np.sqrt(variance), out=t, where=variance > 0)
        assert variance[support.index(0)] == 0 and np.isfinite(t).sum() == 2
        assert variance[0] > 1e-3 and variance[2] > 1e-3
        expected_layers = {"effect": effect, "variance": variance, "t": t,
                           "support": expected_support, "valid": expected_validity}
        comparisons = {"design": (report["design"], x), "variance_factor": (geometry[id], factor)}
        for layer, expected in expected_layers.items():
            saved = nib.load(out / f"{id}-{layer}.nii.gz")
            assert saved.shape == image.shape[:3]
            assert saved.header.get_xyzt_units()[0] == "mm"
            assert int(saved.header["qform_code"]) == 0
            np.testing.assert_array_equal(saved.affine, AFFINE)
            actual = np.asanyarray(saved.dataobj).ravel(order="F")
            if layer in ("support", "valid"):
                np.testing.assert_array_equal(actual, expected)
            else:
                assert np.isnan(actual[1])
                comparisons[layer] = actual[support], expected
            intent = saved.header.get_intent()
            if layer == "t":
                assert intent[:2] == ("t test", (float(df),))
            else:
                assert intent[:2] == ("none", ())
        for name, (actual, expected) in comparisons.items():
            atol = TOLERANCES[name]
            np.testing.assert_allclose(actual, expected, rtol=atol, atol=atol, equal_nan=True)
            errors[f"{id}/{name}"] = float(np.nanmax(np.abs(actual - expected)))
    print(json.dumps({
        "fixture_sha256": sha256(fixture),
        "bold_sha256": spec["sha256"],
        "result_sha256": {path.name: sha256(path) for path in sorted(out.iterdir())},
        "tolerances": TOLERANCES,
        "maximum_absolute_errors": errors,
        "runtime": {"numpy": np.__version__, "nibabel": nib.__version__},
        "execution_receipts": report["execution_receipts"],
    }, indent=2))


def benchmark(stage, executable, phase):
    import resource
    import subprocess

    result = subprocess.run([str(executable.resolve()), str(stage), "cancel", phase],
                            check=True, stdout=subprocess.PIPE, text=True)
    report = json.loads(result.stdout)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        report["peak_rss_bytes"] = rss
    elif sys.platform.startswith("linux"):
        report["peak_rss_bytes"] = rss * 1024
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "prepare-benchmark", "verify"):
        command = commands.add_parser(name)
        command.add_argument("stage", type=Path)
        if name == "verify":
            command.add_argument("output", type=Path)
    timed = commands.add_parser("benchmark")
    timed.add_argument("stage", type=Path)
    timed.add_argument("executable", type=Path)
    timed.add_argument("phase", choices=("loading", "fitting"))
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.stage, args.output)
    elif args.command == "benchmark":
        benchmark(args.stage, args.executable, args.phase)
    else:
        prepare(args.stage, args.command == "prepare-benchmark")


if __name__ == "__main__":
    main()
