"""Stage pinned public BART data and independently verify selected GLS and weighted group fits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import nibabel as nib
import numpy as np

SUBJECTS = ("sub-01", "sub-02", "sub-03")
MODES = ("preserve", "restart")
SPACE = "MNI152NLin2009cAsym_res-2"
TASK = ("pumps_demean", "control_pumps_demean", "cash_demean", "explode_demean")
MOTION = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
RHO = 0.3
STEP = 3


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def stem(subject, run):
    return f"{subject}_task-balloonanalogrisktask_run-{run}"


def prepare(raw, stage):
    for name, source in json.loads(Path(__file__).with_name("source-files.json").read_text()).items():
        path = raw / name
        if not path.exists():
            part = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(source["url"], part)
            if sha(part) != source["sha256"]:
                raise ValueError(f"download checksum mismatch: {name}")
            part.rename(path)
        if sha(path) != source["sha256"]:
            raise ValueError(f"source checksum mismatch: {name}")
    stage.mkdir()
    tr = json.loads((raw / "task-balloonanalogrisktask_bold.json").read_text())["RepetitionTime"]
    support = None
    affine, shape = None, None
    subjects = []
    for subject in SUBJECTS:
        arrays, specs = [], []
        for run in (1, 2):
            prefix = stem(subject, run)
            image = nib.load(raw / f"{prefix}_space-{SPACE}_desc-preproc_bold.nii.gz")
            mask = nib.load(raw / f"{prefix}_space-{SPACE}_desc-brain_mask.nii.gz")
            if affine is None:
                affine, shape = image.affine, image.shape[:3]
            np.testing.assert_array_equal(mask.affine, affine)
            np.testing.assert_array_equal(image.affine, affine)
            assert image.shape[:3] == mask.shape == shape
            assert image.header.get_zooms()[3] == tr
            assert image.header.get_xyzt_units()[0] in ("unknown", "mm")
            axes = (slice(None, None, STEP),) * 3
            retained_mask = np.asanyarray(mask.dataobj)[axes].astype(bool)
            support = retained_mask if support is None else support & retained_mask
            arrays.append(np.array(np.asanyarray(image.dataobj)[axes], dtype="<f4", copy=True))
            confounds = tsv(raw / f"{prefix}_desc-confounds_timeseries.tsv")
            n = image.shape[3]
            assert len(confounds) == n
            motion = [[float(row[k]) for k in MOTION] for row in confounds]
            excluded = {0, 1, n // 2, n // 2 + 1, n - 2, n - 1}
            retained = [
                i for i, row in enumerate(confounds)
                if i not in excluded and row["framewise_displacement"] != "n/a"
                and float(row["framewise_displacement"]) <= 0.5
            ]
            rows = tsv(raw / f"{stem(subject, f'{run:02}')}_events.tsv")
            events = [[float(row["onset"]), TASK.index(row["trial_type"])]
                      for row in rows if row["trial_type"] in TASK]
            specs.append(dict(scans=n, tr=tr, retained=retained, motion=motion, events=events))
        cropped_affine = affine @ np.diag([STEP, STEP, STEP, 1])
        image = nib.Nifti1Image(np.concatenate(arrays, axis=3), cropped_affine)
        image.header.set_zooms((*image.header.get_zooms()[:3], tr))
        image.header.set_xyzt_units("mm", "sec")
        path = stage / f"{subject}.nii.gz"
        nib.save(image, path)
        subjects.append(dict(id=subject, sha256=sha(path), runs=specs))
    fixture = dict(subjects=subjects, support=np.flatnonzero(support.ravel(order="F")).tolist())
    (stage / "fixture.json").write_text(json.dumps(fixture) + "\n")
    print(f"staged {len(subjects)} subjects and {len(fixture['support'])} common lattice voxels")


def reference_subject(stage, subject, support, gap):
    runs = subject["runs"]
    n = sum(r["scans"] for r in runs)
    x = np.zeros((n, 4 + 8 * len(runs)))
    keep = []
    segments = []
    offset = 0
    for i, run in enumerate(runs):
        scans = run["scans"]
        rows = slice(offset, offset + scans)
        local = np.asarray(run["retained"])
        keep.extend(offset + local)
        if gap == "restart":
            segments.extend(np.split(offset + local, np.where(np.diff(local) > 1)[0] + 1))
        else:
            segments.append(offset + local)
        t, c = np.asarray(run["events"]).T
        lag = np.arange(scans)[:, None] * run["tr"] - t
        u = np.where((0 <= lag) & (lag <= 24), lag, 0.0)
        h = np.exp(-u) * (u**5 / 120 - u**15 / (6 * 1307674368000))
        for k in range(4):
            x[rows, k] = h[:, c == k].sum(axis=1)
        j = 4 + 8 * i
        x[rows, j] = 1
        x[rows, j + 1] = np.linspace(-1, 1, scans)
        x[rows, j + 2:j + 8] = run["motion"]
        offset += scans
    path = stage / f"{subject['id']}.nii.gz"
    assert sha(path) == subject["sha256"]
    image = nib.load(path)
    y = np.asanyarray(image.dataobj).reshape((-1, n), order="F")[support].T
    wx, wy = [], []
    for rows in segments:
        covariance = RHO ** np.abs(rows[:, None] - rows) / (1 - RHO**2)
        factor = np.linalg.cholesky(covariance)
        wx.append(np.linalg.solve(factor, x[rows]))
        wy.append(np.linalg.solve(factor, y[rows]))
    wx, wy = np.concatenate(wx), np.concatenate(wy)
    q, r = np.linalg.qr(wx)
    c = np.zeros(x.shape[1])
    c[:2] = [1, -1]
    v = np.linalg.solve(r.T, c)
    projection = q.T @ wy
    d = wy - q @ projection
    df = len(keep) - x.shape[1]
    return x, v @ projection, (v @ v) * (d * d).sum(axis=0) / df, df, keep


def independent_pm(effect, var):
    df = effect.shape[0] - 1

    def moments(tau):
        w = 1 / (var + tau)
        total = w.sum(axis=0)
        mean = (w * effect).sum(axis=0) / total
        q = (w * (effect - mean)**2).sum(axis=0)
        return mean, q, total

    boundary = moments(0)[1] <= df
    low = np.zeros(effect.shape[1])
    high = np.maximum(1., np.var(effect, axis=0, ddof=1))
    while np.any(moments(high)[1] > df):
        high *= 2
    for _ in range(64):
        mid = (low + high) / 2
        above = moments(mid)[1] > df
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    tau = np.where(boundary, 0., (low + high) / 2)
    mean, q, total = moments(tau)
    se = np.sqrt(np.maximum(1., q / df) / total)
    return np.stack((mean, se, tau), axis=1)


def read_assay(root, role, subjects):
    return np.fromfile(root / f"{role}.f64", "<f8").reshape(-1, subjects).T


def verify(stage, result):
    fixture = json.loads((stage / "fixture.json").read_text())
    support, subjects = fixture["support"], fixture["subjects"]
    summary = {"participants": len(subjects), "features": len(support), "results": {}}
    rust_effect = {}
    for gap in MODES:
        started = time.monotonic()
        root = result / gap
        bundle = root / "estimates"
        meta = json.loads((bundle / "manifest.json").read_text())
        effect = read_assay(bundle, "effects", len(subjects))
        var = read_assay(bundle, "variances", len(subjects))
        checked_effects, checked_vars = [], []
        errors = dict(design=0., effect=0., variance=0.)
        dfs = []
        for i, s in enumerate(subjects):
            design, e, v, df, keep = reference_subject(stage, s, support, gap)
            fit = meta["metadata"]["fit_receipts"][i]["provenance"]
            assert fit["verified_source_sha256"] == s["sha256"]
            assert fit["gaps"] == gap and fit["fit_rows"] == keep
            assert fit["run_lengths"] == [r["scans"] for r in s["runs"]]
            assert fit["residual_df"] == df
            rust_design = np.asarray(json.loads((result / f"{s['id']}-design.json").read_text()))
            for name, actual, expected in [
                ("design", rust_design, design), ("effect", effect[i], e), ("variance", var[i], v)
            ]:
                np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-9)
                errors[name] = max(errors[name], float(np.max(np.abs(actual - expected))))
            dfs.append(df)
            checked_effects.append(e)
            checked_vars.append(v)
        expected = independent_pm(np.asarray(checked_effects), np.asarray(checked_vars))
        actual = np.asarray(json.loads((root / "group.json").read_text()))
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=2e-8)
        errors["group_effect_se_tau"] = np.max(np.abs(actual - expected), axis=0).tolist()
        rust_effect[gap] = effect
        summary["results"][gap] = dict(max_abs_errors=errors, residual_df=dfs,
                                        verify_seconds=time.monotonic() - started)
    check = float(np.max(np.abs(rust_effect["preserve"] - rust_effect["restart"])))
    assert check > 1e-5, "the two gap policies must give distinguishable effects"
    summary.update(max_abs_effect_difference_between_gap_policies=check,
                   rust=json.loads((result / "result.json").read_text()),
                   numpy=np.__version__, nibabel=nib.__version__)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "verify"])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        args.first.mkdir(parents=True, exist_ok=True)
        prepare(args.first, args.second)
    else:
        verify(args.first, args.second)
