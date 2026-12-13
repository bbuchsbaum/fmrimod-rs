"""Task-data extension. One training run and two test runs per BART participant."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from hashlib import file_digest
from concurrent.futures import ThreadPoolExecutor
import tempfile

import numpy as np
import nibabel as nib

from analyze import save_json, sha
from public_data import AFNI, ROOT, run, digest
from simulation import standardized

N = 300
TR = 2.0
SEED = 5130401
EVENTS = ("control_pumps_demean", "cash_demean", "explode_demean", "pumps_demean")


def model(text, motion):
    sample = np.arange(N) * TR
    data = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    cols = [
        np.cos(np.pi * (np.arange(N) + 0.5)[:, None] * np.arange(1, 10) / N),
        motion,
    ]
    effects = []
    for name in EVENTS:
        trials = [r for r in data if r["trial_type"] == name]
        onset = np.array([float(r["onset"]) for r in trials])
        duration = np.array([float(r["duration"]) for r in trials])
        values = np.array([0.0 if r[name] == "n/a" else float(r[name]) for r in trials])
        # Midpoint integration of the unit-height epoch. An event at or
        # beyond the final sample has no response inside the fitted run.
        response = np.zeros((N, len(trials)))
        for k in range(8):
            delta = np.maximum(
                0.0, sample[:, None] - onset - duration * (k + 0.5) / 8.0
            )
            response += (
                (delta / 5) ** 5 * np.exp(5 - delta)
                - (delta / 15) ** 15 * np.exp(15 - delta) / 6
            ) / 8.0
        response *= np.where(duration > 0.0, duration, 1.0)
        modulator = response @ (values - values.mean())
        if modulator.std() > 1.0e-9:
            cols.append(modulator)
        effects.append(response.sum(1))
    # Leave the pump main effect last in every design. Drop redundant
    # nuisance terms if a run lacks support for a parametric modulator.
    target = standardized(effects[-1])
    base = np.column_stack([np.ones(N), target])
    for col in np.column_stack([*cols, *effects[:-1]]).T:
        if col.std() <= 1.0e-9:
            continue
        trial = np.column_stack([base, standardized(col)])
        if np.linalg.cond(trial) < 1.0e6:
            base = trial
    x = base[:, [0, *range(2, base.shape[1]), 1]]
    assert np.isfinite(x).all() and np.linalg.matrix_rank(x) == x.shape[1]
    return x


def stage(folder, entry, index, cache):
    key = entry["subject"]
    archive = folder / (key + ".npz")
    record = folder / (key + ".json")
    if record.exists() and archive.exists():
        item = json.loads(record.read_text())
        assert (
            item["pair"] == entry
            and item["index"] == index
            and item["script"] == digest(__file__)
        )
        with np.load(archive) as f:
            assert item["arrays"] == {k: sha(f[k]) for k in f}
        return item
    item = dict(pair=entry, index=index, inputs=[], script=digest(__file__))
    a = {}
    with tempfile.TemporaryDirectory(dir=folder) as wd:
        wd = Path(wd)
        for j, source in enumerate(entry["runs"]):
            event = cache / (source["stem"] + "_events.tsv")
            orig = cache / (source["stem"] + "_bold.nii.gz")
            assert digest(event) == source["events"]
            with orig.open("rb") as f:
                assert file_digest(f, "md5").hexdigest() == source["md5"]
            item["inputs"].append(digest(orig))
            (wd / f"raw{j}.nii.gz").symlink_to(orig)
            assert orig.stat().st_size == source["bytes"]
            image = nib.load(orig)
            assert list(image.shape) == source["geometry"] and image.shape[-1] == N
            assert abs(image.header.get_zooms()[3] - TR) < 1.0e-5
            out = f"run{j}.nii"
            run(
                wd,
                "3dvolreg",
                "-base",
                "run0.nii[0]" if j else "0",
                "-cubic",
                "-float",
                "-1Dfile",
                f"m{j}.1D",
                "-prefix",
                out,
                f"raw{j}.nii.gz",
            )
            a["x" + str(j)] = model(event.read_text(), np.loadtxt(wd / f"m{j}.1D"))
            registered = nib.load(wd / out)
            spacing = np.array(registered.header.get_zooms()[:3], dtype=float)
            if j == 0:
                run(wd, "3dAutomask", "-prefix", "mask.nii", out)
                mask = np.asarray(nib.load(wd / "mask.nii").dataobj) > 0
                mid = int(np.median(np.nonzero(mask)[2]))
                slab = slice(mid - 4, mid + 5)
                mask = mask[:, :, slab]
                center = np.flatnonzero(np.abs(np.argwhere(mask)[:, 2] - 4) <= 1)
                ids = np.sort(
                    np.random.default_rng([SEED, index]).choice(
                        center, min(512, len(center)), replace=False
                    )
                )
                a.update(mask=mask, ids=ids, spacing=spacing)
                item.update(middle=mid, voxels=int(mask.sum()), targets=len(ids))
            np.testing.assert_allclose(spacing, a["spacing"], atol=1.0e-5)
            v = np.asarray(registered.dataobj[:, :, slab, :], dtype="<f4")[
                mask
            ].T.copy()
            if j:
                a["y" + str(j)] = v[:, ids]
            else:
                shift = max(0.0, 1.0 - float(v.min()))
                a["y0"] = v + np.float32(shift)
                item["shift"] = shift
            assert np.isfinite(v).all()
    item["arrays"] = {k: sha(v) for k, v in a.items()}
    item["ranks"] = [a[f"x{k}"].shape[1] for k in range(3)]
    np.savez(archive, **a)
    save_json(record, item)
    return item


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert {k: digest(shutil.which(k)) for k in AFNI} == AFNI
    a.folder.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "bart-pairs.json"
    participants = json.loads(lock.read_text())["chosen"]
    assert len(participants) == 16 and all(len(v["runs"]) == 3 for v in participants)
    result = dict(script=digest(__file__), afni=AFNI, pairs=digest(lock), records=[])

    def process(index):
        return stage(a.folder, participants[index], index, a.cache.resolve())

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for item in pool.map(process, range(len(participants))):
            result["records"].append(item)
            print(
                item["pair"]["subject"],
                item["ranks"],
                item["voxels"],
                item["targets"],
                flush=True,
            )
    save_json(a.folder / "bart-staged.json", result)


if __name__ == "__main__":
    main()
