"""Fresh matched test for within-run selection of the pooling method."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.linalg import toeplitz

from analyze import sha
from metrics import METHODS, angular_loss, interval
from native import ROOT, Spm, digest, fit, NATIVE
from rust import REPO, stream
import continuous_data as cont
from continuous import source as continuous_source
from motor_data import PEOPLE
from public_test import predict
from simulation import draw, TASKS, laws
import supplement

OPTIONS = ("adaptive", "local-AR6", "nonspatial")
ALL = METHODS + supplement.METHODS
EXECUTABLE = Path(
    os.environ.get("POOLING_CHECK", REPO / "target/release/examples/pooling_check")
)
COUNT = 500
BATCH = 10
FIRST = 10000
PANELS = (*TASKS, "smooth", "permuted")
SEED = 5133012
SAMPLE = 256


def selection(x, tr, mask, spacing, images, targets=()):
    count = min(int(mask.sum()), SAMPLE)
    ids = np.sort(np.random.default_rng(SEED).choice(mask.sum(), count, replace=False))
    settings = dict(
        x_bits=x.astype("<f8").view("<u8").tolist(),
        tr=tr,
        maps=len(images),
        spacing=spacing.tolist(),
        sites=np.argwhere(mask).tolist(),
        assessment=ids.tolist(),
        check=list(map(int, targets)),
    )
    with tempfile.TemporaryFile() as f:
        f.write((json.dumps(settings, separators=(",", ":")) + "\n").encode())
        for y in images:
            assert y.shape == (len(x), mask.sum()) and y.dtype == np.float32
            f.write(y.astype("<f4", copy=False).tobytes())
        f.seek(0)
        s = subprocess.check_output([str(EXECUTABLE)], stdin=f, text=True)
    reports = [json.loads(row) for row in s.splitlines()]
    assert len(reports) == len(images)
    for r in reports:
        if "error" not in r:
            assert r["selected"] in OPTIONS and r["requested"] == count
            assert min(r["common"]) >= 0.95 * count and np.isfinite(r["loss"]).all()
            assert OPTIONS[np.mean(r["loss"], axis=0).argmin()] == r["selected"]
    return reports, ids


def image(key, index, verification=False):
    if key in TASKS:
        m = draw(key, "verification" if verification else "transfer", index)
        return (
            m.x,
            m.tr,
            m.mask,
            m.spacing,
            m.y,
            m.ids,
            laws(key)[m.truth, :25],
            m.fingerprint(),
        )
    pair = cont.draw(index, verification)
    j = ("smooth", "permuted").index(key)
    y = pair.images[j]
    return cont.X, cont.TR, cont.MASK, cont.SPACING, y, pair.ids, pair.rho, sha(y)


def check(folder):
    report = {}
    for key in PANELS:
        x, tr, mask, spacing, y, targets, _, fingerprint = image(key, 1901, True)
        targets = targets[:6]
        result, ids = selection(x, tr, mask, spacing, [y], targets)
        item = result[0]
        # Independent scoring in a smaller orthogonal residual coordinate
        # system. Fit using orthonormalized columns to test basis invariance.
        n = (len(x) - 4) // 2
        losses = []
        common = []
        for a, b in [(0, len(x) - n), (len(x) - n, 0)]:
            u, q, _ = np.linalg.svd(x[a : a + n], full_matrices=False)
            full = u[:, q > q[0] * 1e-12]
            raw, _, _ = stream(
                full,
                tr,
                mask,
                spacing,
                [(ids, y[a : a + n])],
                1,
                len(ids),
                n - 1,
                methods=OPTIONS,
                folder=folder,
            )
            score = np.array(
                [
                    angular_loss(row[:, 3:], x[b : b + n], y[b : b + n, ids])
                    for row in raw[0]
                ]
            )
            ok = np.isfinite(score).all(axis=0)
            common.append(int(ok.sum()))
            losses.append(score[:, ok].mean(1))
        assert item["common"] == common
        err = float(np.max(np.abs(losses - np.array(item["loss"]))))
        assert err < 1e-6, (key, err)
        method = item["selected"]
        raw, _, _ = stream(
            x,
            tr,
            mask,
            spacing,
            [(targets, y)],
            1,
            len(targets),
            len(x) - 1,
            methods=(method,),
            folder=folder,
        )
        errors = []
        for check, row, i in zip(item["checks"], raw[0, 0], targets):
            assert i == check["voxel"]
            rho = np.r_[1.0, row[3:]]
            ar = np.linalg.solve(toeplitz(rho[:6]), rho[1:7])
            expected = np.r_[row[:3], rho, ar]
            got = np.r_[
                check["effect"], check["se"], check["df"], check["rho"], check["ar"]
            ]
            errors.append(float(np.max(abs(got - expected))))
            np.testing.assert_allclose(got, expected, rtol=1.0e-8, atol=1.0e-8)
        assert len(errors) == 6
        report[key] = dict(
            method=method,
            input=fingerprint,
            locations=sha(ids),
            common=common,
            max_loss_error=err,
            max_refit_error=max(errors),
        )
        print(key, method, err, max(errors), flush=True)
    return report


def sources():
    active = continuous_source()
    assert (
        json.loads((ROOT / "results/continuous-inputs.json").read_text())["files"]
        == active
    )
    paths = [
        ROOT / s
        for s in [
            "SELECTION.md",
            "selection.py",
            "motor_data.py",
            "motor-pairs.json",
            "pooling.R",
            "results/continuous-inputs.json",
        ]
    ]
    paths += [
        REPO / "crates" / "fmrimod" / p
        for p in [
            "Cargo.toml",
            "src/lib.rs",
            "src/pooling.rs",
            "examples/pooling_check.rs",
            "tests/pooling.rs",
            "tests/fixtures/pooling.json",
        ]
    ]
    return {str(p.relative_to(REPO)): digest(p) for p in paths}


def simulate(job):
    folder, token, key, start = job
    out = folder / f"{key}-{start:05}.npz"
    if out.exists():
        with np.load(out) as z:
            assert z["token"].item() == token and z["start"].item() == start
        return False
    inputs = [image(key, i) for i in range(start, start + BATCH)]
    x, tr, mask, spacing = inputs[0][:4]
    images = [m[4] for m in inputs]
    decisions, ids = selection(x, tr, mask, spacing, images)
    maps = [(m[5], m[4]) for m in inputs]
    rust, _, _ = stream(x, tr, mask, spacing, maps, BATCH, 54, 24, folder=folder)
    result = []
    with Spm() as spm:
        for i, (ix, y) in enumerate(maps):
            with tempfile.TemporaryDirectory(dir=folder) as wd:
                native = fit(Path(wd), x, tr, mask, spacing, y, ix, NATIVE, spm=spm)
            extra, _, _ = supplement.compare(x, y, ix, mask, spacing, 24)
            result.append(
                np.concatenate([np.stack([native[k] for k in NATIVE]), rust[i], extra])
            )
    temp = out.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(
            f,
            token=token,
            start=start,
            assessed=sha(ids),
            decisions=json.dumps(decisions),
            raw=np.stack(result),
            reference=np.stack([m[6] for m in inputs]),
            inputs=[m[7] for m in inputs],
        )
    temp.replace(out)
    return True


def participant(job):
    folder, token, staging, entry = job
    name = entry["name"]
    out = folder / (name + ".npz")
    if out.exists():
        with np.load(out) as z:
            assert z["token"].item() == token and json.loads(z["meta"].item()) == entry
        return False
    with np.load(staging / (name + ".npz")) as f:
        a = dict(f)
    assert entry["arrays"] == {k: sha(v) for k, v in a.items()}
    x, x2, mask, spacing, y, test, idx = [
        a[k] for k in ["x0", "x1", "mask", "spacing", "y0", "y1", "ids"]
    ]
    choice, columns = selection(x, 2.5, mask, spacing, [y])
    base = predict(folder, x, x2, mask, spacing, y, test, idx, 2.5)
    extra, _, _ = supplement.compare(x, y, idx, mask, spacing, len(x) - 1)
    score = np.array([angular_loss(row[:, 3:], x2, test) for row in extra])
    temp = out.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(
            f,
            token=token,
            meta=json.dumps(entry),
            assessed=sha(columns),
            decision=json.dumps(choice[0]),
            loss=np.concatenate([base["loss"], score]),
            audit=base["audit"],
            native=base["estimates"],
            extra=sha(extra),
            intervals=np.concatenate([base["intervals"], interval(extra)]),
        )
    temp.replace(out)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mode", choices=["freeze", "simulate", "motor"], required=True)
    a = p.parse_args()
    folder = a.root / "selection"
    folder.mkdir(parents=True, exist_ok=True)
    pin = ROOT / "results/selection-inputs.json"
    metadata = dict(
        files=sources(),
        executable=digest(EXECUTABLE),
        panels=list(PANELS),
        first=FIRST,
        count=COUNT,
        batch=BATCH,
        methods=list(ALL),
        assessment=SAMPLE,
        seed=SEED,
    )
    if a.mode == "freeze":
        checks = check(folder)
        with pin.open("x") as f:
            f.write(
                json.dumps(
                    dict(metadata, verification=checks), indent=2, sort_keys=True
                )
                + "\n"
            )
        return
    stamp = json.loads(pin.read_text())
    assert all(stamp[k] == v for k, v in metadata.items())
    token = digest(pin)
    if a.mode == "simulate":
        jobs = [
            (folder, token, key, i)
            for key in PANELS
            for i in range(FIRST, FIRST + COUNT, BATCH)
        ]
        runner = simulate
    else:
        source = a.root / "motor"
        stage = json.loads((source / "motor-staged.json").read_text())
        assert stage["pairs"] == digest(ROOT / "motor-pairs.json")
        assert stage["script"] == digest(ROOT / "motor_data.py")
        assert [r["name"] for r in stage["records"]] == PEOPLE
        assert all(r["script"] == stage["script"] for r in stage["records"])
        jobs = [(folder, token, source, r) for r in stage["records"]]
        runner = participant
    now = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n, done in enumerate(pool.map(runner, jobs), 1):
            if done:
                print(
                    n,
                    "of",
                    len(jobs),
                    jobs[n - 1][2] if runner == simulate else PEOPLE[n - 1],
                    round(time.monotonic() - now, 1),
                    "seconds",
                    flush=True,
                )


if __name__ == "__main__":
    main()
