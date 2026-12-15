"""Read-only public motor test-retest staging with session alignment checks."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

import nibabel as nib
import numpy as np

from analyze import save_json, sha
from public_data import ROOT, AFNI, run, digest
from simulation import standardized

TR = 2.5
N = 184
TASK = "task-fingerfootlips"
PEOPLE = [f"sub-{i:02d}" for i in range(1, 11)]
SEED = 5133033


def model(events, motion):
    assert len(events) == 15 and motion.shape == (N, 6)
    t = np.arange(N) * TR
    dct = np.cos(np.pi * (np.arange(N) + 0.5)[:, None] * np.arange(1, 8) / N)
    effects = []
    for kind in ("Foot", "Lips", "Finger"):
        regressor = np.zeros(N)
        for trial in events:
            if trial["trial_type"] != kind:
                continue
            width = float(trial["duration"])
            onset = float(trial["onset"])
            z = np.maximum(
                0.0, t[:, None] - onset - width * (np.arange(32) + 0.5) / 32.0
            )
            h = (z / 5) ** 5 * np.exp(5 - z) - (z / 15) ** 15 * np.exp(15 - z) / 6.0
            regressor += float(trial["weight"]) * width * h.mean(1)
        effects.append(regressor)
    x = np.column_stack(
        [np.ones(N), standardized(np.column_stack([dct, motion, *effects]))]
    )
    assert x.shape == (N, 17) and np.linalg.cond(x) < 1.0e6
    return x


def stage(folder, source, index, manifest):
    name = PEOPLE[index]
    record = folder / (name + ".json")
    data = folder / (name + ".npz")
    if record.exists() and data.exists():
        r = json.loads(record.read_text())
        assert r["script"] == digest(__file__) and r["name"] == name
        assert r["inputs"] == {
            k: v for k, v in manifest.items() if k.startswith(name + "/")
        }
        with np.load(data) as a:
            assert r["arrays"] == {k: sha(a[k]) for k in a}
        return r
    r = dict(name=name, script=digest(__file__), inputs={})
    events = list(
        csv.DictReader(
            (source / (TASK + "_events.tsv")).read_text().splitlines(), delimiter="\t"
        )
    )
    a = {}
    with tempfile.TemporaryDirectory(dir=folder) as wd:
        temp = Path(wd)
        for j, session in enumerate(["test", "retest"]):
            f = f"{name}/ses-{session}/func/{name}_ses-{session}_{TASK}_bold.nii.gz"
            assert digest(source / f) == manifest[f]
            r["inputs"][f] = manifest[f]
            orig = temp / f"input{j}.nii.gz"
            orig.symlink_to(source / f)
            im = nib.load(orig)
            assert im.shape == (64, 64, 30, N)
            np.testing.assert_allclose(
                im.header.get_zooms(), [4, 4, 4, TR], atol=2.0e-4, rtol=0.0
            )
            out = f"run{j}.nii"
            run(
                temp,
                "3dvolreg",
                "-base",
                "run0.nii[0]" if j else "0",
                "-float",
                "-twopass",
                "-twodup",
                "-heptic",
                "-zpad",
                "8",
                "-1Dfile",
                f"motion{j}.1D",
                "-prefix",
                out,
                orig.name,
            )
            motion = np.loadtxt(temp / f"motion{j}.1D")
            a["x" + str(j)] = model(events, motion)
            run(temp, "3dAutomask", "-prefix", f"mask{j}.nii", out)
            brain = np.asarray(nib.load(temp / f"mask{j}.nii").dataobj) > 0
            series = np.asarray(nib.load(temp / out).dataobj, dtype="<f4")
            assert np.isfinite(series).all()
            mean = series.mean(-1, dtype=float)
            if not j:
                original = brain
                first = mean
                mid = int(np.median(np.nonzero(brain)[2]))
                slab = slice(mid - 4, mid + 5)
                mask = brain[:, :, slab]
                center = np.flatnonzero(np.abs(np.argwhere(mask)[:, 2] - 4) <= 1)
                ids = np.sort(
                    np.random.default_rng([SEED, index]).choice(
                        center, min(512, len(center)), replace=False
                    )
                )
                a.update(mask=mask, ids=ids, spacing=np.array([4.0, 4.0, 4.0]))
                r.update(middle=mid, voxels=int(mask.sum()), targets=len(ids))
                y = series[:, :, slab, :][mask].T.copy()
                shift = max(0.0, 1.0 - float(y.min()))
                r["shift"] = shift
                a["y0"] = y + np.float32(shift)
            else:
                # Retest images assess alignment only. No second-session
                # mask filters, replaces or downweights any test location.
                union = brain | original
                r["dice"] = (
                    2.0
                    * np.count_nonzero(brain & original)
                    / (brain.sum() + original.sum())
                )
                r["mean_correlation"] = np.corrcoef(mean[union], first[union])[0, 1]
                r["overlap_targets"] = int(brain[:, :, slab][mask][ids].sum())
                a["y1"] = series[:, :, slab, :][mask][ids].T.copy()
    r["arrays"] = {k: sha(v) for k, v in a.items()}
    np.savez(data, **a)
    save_json(record, r)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    source = a.source.resolve()
    a.folder.mkdir(parents=True, exist_ok=True)
    assert {k: digest(shutil.which(k)) for k in AFNI} == AFNI
    pin = ROOT / "motor-pairs.json"
    locked = json.loads(pin.read_text())
    for ext in ["_events.tsv", "_bold.json"]:
        assert digest(source / (TASK + ext)) == locked[TASK + ext]
    assert (
        json.loads((source / (TASK + "_bold.json")).read_text())["RepetitionTime"] == TR
    )
    rows = []
    for i in range(len(PEOPLE)):
        r = stage(a.folder, source, i, locked)
        rows.append(r)
        print(
            r["name"],
            r["voxels"],
            r["targets"],
            round(r["dice"], 3),
            round(r["mean_correlation"], 3),
            r["overlap_targets"],
            flush=True,
        )
    save_json(
        a.folder / "motor-staged.json",
        dict(script=digest(__file__), pairs=digest(pin), afni=AFNI, records=rows),
    )


if __name__ == "__main__":
    main()
