"""Qualify one public ds000030 cohort with independent NiBabel and NumPy paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request

import nibabel as nib
import numpy as np

IDS = ["sub-10159", "sub-10171", "sub-10189"]
BASE = "https://s3.amazonaws.com/openneuro/ds000030/ds000030_R1.0.5/uncompressed"
SPACE = "MNI152NLin2009cAsym"
RHO = 0.3
MOTION = ["X", "Y", "Z", "RotX", "RotY", "RotZ"]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def prepare(raw, stage):
    source_hashes = json.loads(Path(__file__).with_name("source-sha256.json").read_text())
    stage.mkdir()
    subjects = []
    mask, affine = None, None
    for id in IDS:
        task = f"{id}_task-stopsignal"
        paths = {
            "image": f"derivatives/fmriprep/{id}/func/{task}_bold_space-{SPACE}_preproc.nii.gz",
            "mask": f"derivatives/fmriprep/{id}/func/{task}_bold_space-{SPACE}_brainmask.nii.gz",
            "confounds": f"derivatives/fmriprep/{id}/func/{task}_bold_confounds.tsv",
            "events": f"{id}/func/{task}_events.tsv",
            "metadata": f"{id}/func/{task}_bold.json",
        }
        source = {}
        for kind, key in paths.items():
            file = raw / Path(key).name
            if not file.exists():
                urllib.request.urlretrieve(f"{BASE}/{key}", file)
            if sha256(file) != source_hashes[file.name]:
                raise RuntimeError(f"source hash mismatch: {file.name}")
            source[kind] = file

        image = nib.load(source["image"])
        support = nib.load(source["mask"])
        np.testing.assert_array_equal(image.affine, support.affine)
        if affine is None:
            affine = image.affine
        np.testing.assert_array_equal(affine, image.affine)
        included = np.asanyarray(support.dataobj).astype(bool)
        mask = included if mask is None else mask & included
        spatial, temporal = image.header.get_xyzt_units()
        assert spatial in ("unknown", "mm") and temporal == "sec"
        tr = json.loads(source["metadata"].read_text())["RepetitionTime"]
        assert tr == image.header.get_zooms()[3]
        header = image.header.copy()
        header.set_xyzt_units("mm", "sec")
        local = stage / f"{id}.nii"
        nib.save(nib.Nifti1Image(np.asanyarray(image.dataobj), image.affine, header), local)
        local.chmod(0o444)
        np.testing.assert_array_equal(nib.load(local).affine, image.affine)
        events = [[float(r["onset"]), r["trial_type"]]
                  for r in table(source["events"]) if r["trial_type"] in ("GO", "STOP")]
        confounds = table(source["confounds"])
        assert len(confounds) == image.shape[3]
        motion = [[float(r[key]) for key in MOTION] for r in confounds]
        retained = [i for i, r in enumerate(confounds)
                    if r["FramewiseDisplacement"] != "n/a" and float(r["FramewiseDisplacement"]) <= 0.5]
        subjects.append(dict(id=id, staged_sha256=sha256(local), tr=tr, events=events,
                             motion=motion, retained=retained))
    support = np.flatnonzero(mask.ravel(order="F")).tolist()
    (stage / "fixture.json").write_text(json.dumps(dict(subjects=subjects, support=support)))
    print(f"prepared {len(subjects)} subjects and {len(support)} shared voxels")


def independent_fit(image, spec, support, contrast=None):
    n = image.shape[3]
    scan = np.arange(n)[:, None] * spec["tr"]
    onsets, labels = zip(*spec["events"])
    lag = scan - onsets
    active = (0 <= lag) & (lag <= 24)
    t = np.where(active, lag, 0)
    h = np.exp(-t) * (t**5 / 120 - t**15 / (6 * 1307674368000))
    labels = np.array(labels)
    x = np.column_stack((np.ones(n), h[:, labels == "GO"].sum(axis=1),
                         h[:, labels == "STOP"].sum(axis=1), np.linspace(-1, 1, n),
                         np.asarray(spec["motion"])))
    rows = np.asarray(spec["retained"])
    cov = RHO ** np.abs(rows[:, None] - rows) / (1 - RHO**2)
    chol = np.linalg.cholesky(cov)
    wx = np.linalg.solve(chol, x[rows])
    q, r = np.linalg.qr(wx)
    if contrast is None:
        contrast = np.array([0., -1., 1., 0., 0., 0., 0., 0., 0., 0.])
    direction = np.linalg.solve(r.T, contrast)
    geometry = direction @ direction
    df = len(rows) - x.shape[1]
    y = np.asanyarray(image.dataobj).reshape((-1, n), order="F")
    effects, variances = [], []
    for offset in range(0, len(support), 2048):
        features = support[offset:offset + 2048]
        wy = np.linalg.solve(chol, np.asarray(y[features, :][:, rows], dtype=float).T)
        projection = q.T @ wy
        residual = wy - q @ projection
        effects.extend(direction @ projection)
        variances.extend(geometry * (residual**2).sum(axis=0) / df)
    return x, effects, variances, df


def verify(stage, result):
    fixture = json.loads((stage / "fixture.json").read_text())
    support = fixture["support"]
    bundle = result / "estimates"
    metadata = json.loads((bundle / "manifest.json").read_text())
    assert metadata["version"] == 2
    effect = np.fromfile(bundle / "effects.f64", "<f8").reshape(-1, len(IDS)).T
    variance = np.fromfile(bundle / "variances.f64", "<f8").reshape(-1, len(IDS)).T
    result_receipt = json.loads((result / "result.json").read_text())
    assert result_receipt["schema_version"] == 2
    assert result_receipt["fixture_sha256"] == sha256(stage / "fixture.json")
    expected = {"estimates/manifest.json", "effect.nii", "statistic.nii.gz"}
    expected.update(f"{id}-design.json" for id in IDS)
    assert set(result_receipt["file_sha256"]) == expected
    for file, digest in result_receipt["file_sha256"].items():
        assert sha256(result / file) == digest, file
    max_errors = dict(design=0., first_level_effect=0., first_level_variance=0.)
    independent_effects = []
    for i, spec in enumerate(fixture["subjects"]):
        id = spec["id"]
        image_path = stage / f"{id}.nii"
        assert sha256(image_path) == spec["staged_sha256"]
        image = nib.load(image_path)
        x, beta, var, df = independent_fit(image, spec, support)
        rust_x = np.asarray(json.loads((result / f"{id}-design.json").read_text()))
        fit = metadata["metadata"]["fit_receipts"][i]["provenance"]
        assert fit["residual_df"] == df and fit["verified_source_sha256"] == spec["staged_sha256"]
        assert fit["fit_rows"] == spec["retained"] and fit["gaps"] == "preserve"
        for name, actual, expected, atol, rtol in [
            ("design", rust_x, x, 1e-12, 1e-12),
            ("first_level_effect", effect[i], beta, 5e-8, 5e-9),
            ("first_level_variance", variance[i], var, 5e-8, 5e-9),
        ]:
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
            max_errors[name] = max(max_errors[name], float(np.max(np.abs(actual - expected))))
        independent_effects.append(beta)
    means = np.mean(independent_effects, axis=0)
    sem = np.std(independent_effects, axis=0, ddof=1) / np.sqrt(len(IDS))
    for name, expected, atol, rtol in [
        ("effect.nii", means, 5e-8, 5e-9),
        ("statistic.nii.gz", means / sem, 1e-6, 2e-7),
    ]:
        map_image = nib.load(result / name)
        assert map_image.shape == image.shape[:3]
        assert map_image.header.get_xyzt_units()[0] == "mm"
        assert map_image.header["sform_code"] != 0 and map_image.header["qform_code"] == 0
        np.testing.assert_array_equal(map_image.affine, image.affine)
        flat = np.asarray(map_image.dataobj).ravel(order="F")
        assert int(np.isfinite(flat).sum()) == len(support)
        np.testing.assert_allclose(flat[support], expected, rtol=rtol, atol=atol)
        max_errors[name] = float(np.max(np.abs(flat[support] - expected)))
    result_receipt.update(max_errors=max_errors, nibabel=nib.__version__, numpy=np.__version__,
                          retained_scans=[len(s["retained"]) for s in fixture["subjects"]])
    print(json.dumps(result_receipt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "verify"])
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        a.first.mkdir(parents=True, exist_ok=True)
        prepare(a.first, a.second)
    else:
        verify(a.first, a.second)
