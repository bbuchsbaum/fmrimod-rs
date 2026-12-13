"""Test one extra pooling option. No access to test scores in this script."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import toeplitz

from analyze import sha, table
from metrics import angular_loss
from native import ROOT, digest
from rust import stream
from rust_batch import check_lock
from selection import sources, image, SEED, FIRST, COUNT, PANELS, BATCH, SAMPLE, PEOPLE

ORIGINAL = ROOT / "results/selection-inputs.json"
LOCK = ROOT / "results/shared-inputs.json"


def metadata():
    assert json.loads(ORIGINAL.read_text())["files"] == sources()
    return dict(
        selector=digest(ORIGINAL),
        candidate=check_lock(),
        files={
            f: digest(ROOT / f)
            for f in ("shared_check.py", "SHARED.md", "analyze_shared.py")
        },
    )


def basis(x):
    u, d, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, d > d[0] * 1e-12]


def direct(rho, x, y):
    # Determinant and quadratic forms in the full projected time space.
    projection = np.eye(len(x)) - x @ x.T
    v = (
        projection @ toeplitz(np.r_[1.0, rho]) @ projection
        + np.eye(len(x))
        - projection
    )
    sign, logdet = np.linalg.slogdet(v)
    assert sign > 0
    z = projection @ y
    ratios = np.sum(z * np.linalg.solve(v, z), axis=0) / np.sum(z * z, axis=0)
    return (logdet / (len(x) - x.shape[1]) + np.log(ratios)) / 2


def score(folder, panel, start, x, tr, mask, spacing, images, hashes, verify=False):
    sample = np.sort(
        np.random.default_rng(SEED).choice(mask.sum(), SAMPLE, replace=False)
    )
    ids = sample if verify else sample[[0, -1]]
    n = (len(x) - 4) // 2
    rows = [
        dict(
            panel=panel,
            index=start + i if isinstance(start, int) else start,
            input=p,
            assessment=sha(sample),
        )
        for i, p in enumerate(hashes)
    ]
    errors = []
    for k, (a, b) in enumerate([(0, len(x) - n), (len(x) - n, 0)]):
        left = basis(x[a : a + n])
        right = basis(x[b : b + n])
        raw, _, _ = stream(
            left,
            tr,
            mask,
            spacing,
            [(ids, y[a : a + n]) for y in images],
            len(images),
            len(ids),
            n - 1,
            methods=("shared-shape",),
            folder=folder,
        )
        for r, y, fit in zip(rows, images, raw, strict=True):
            rho = fit[0, :, 3:]
            r[f"shape{k}"] = sha(rho[0])
            if np.isfinite(rho).all():
                np.testing.assert_allclose(
                    rho, rho[[0]].repeat(len(ids), axis=0), rtol=0.0, atol=1e-13
                )
                z = y[b : b + n, sample].astype(float)
                loss = angular_loss(rho[[0]].repeat(SAMPLE, axis=0), right, z)
                if verify:
                    errors.append(
                        float(np.max(np.abs(loss - direct(rho[0], right, z))))
                    )
            else:
                loss = np.full(SAMPLE, np.nan)
            r[f"common{k}"] = int(np.isfinite(loss).sum())
            r[f"loss{k}"] = float(loss.mean()) if r[f"common{k}"] == SAMPLE else None
    if verify:
        assert len(errors) == 2 and np.isfinite(errors).all() and max(errors) < 1e-8
        return dict(input=hashes[0], max_error=max(errors), comparisons=2 * SAMPLE)
    return rows


def batch(job):
    folder, pin, panel, i = job
    output = folder / f"{panel}-{i:05d}.json"
    if not output.exists():
        fields = [image(panel, j) for j in range(i, i + BATCH)]
        rows = score(
            folder,
            panel,
            i,
            *fields[0][:4],
            [m[4] for m in fields],
            [m[7] for m in fields],
        )
        pending = output.with_suffix(".pending")
        pending.write_text(json.dumps(dict(pin=pin, rows=rows), allow_nan=False) + "\n")
        pending.replace(output)
    result = json.loads(output.read_text())
    assert result["pin"] == pin and len(result["rows"]) == BATCH
    return result["rows"]


def motor(folder, root):
    stage = root / "motor"
    records = json.loads((stage / "motor-staged.json").read_text())["records"]
    assert [r["name"] for r in records] == PEOPLE
    rows = []
    for name, r in zip(PEOPLE, records):
        with np.load(stage / (name + ".npz")) as z:
            a = {k: z[k] for k in ("x0", "mask", "spacing", "y0")}
        assert all(r["arrays"][k] == sha(v) for k, v in a.items())
        rows.extend(
            score(
                folder,
                "motor",
                name,
                a["x0"],
                2.5,
                a["mask"],
                a["spacing"],
                [a["y0"]],
                [sha(a["y0"])],
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--mode", choices=["freeze", "simulate", "motor"], required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    d = a.root / "shared"
    d.mkdir(exist_ok=True)
    meta = metadata()
    if a.mode == "freeze":
        checks = {}
        for panel in PANELS:
            x, tr, mask, spacing, y, _, _, f = image(panel, 2905, True)
            checks[panel] = score(d, panel, 2905, x, tr, mask, spacing, [y], [f], True)
            print(panel, checks[panel]["max_error"], flush=True)
        with LOCK.open("x") as f:
            f.write(
                json.dumps(dict(**meta, checks=checks), indent=2, sort_keys=True) + "\n"
            )
        return
    lock = json.loads(LOCK.read_text())
    assert all(lock[k] == v for k, v in meta.items())
    pin = digest(LOCK)
    if a.mode == "motor":
        result = motor(d, a.root)
    else:
        jobs = [
            (d, pin, k, i) for k in PANELS for i in range(FIRST, FIRST + COUNT, BATCH)
        ]
        start = time.monotonic()
        result = []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for j, part in enumerate(pool.map(batch, jobs), 1):
                result.extend(part)
                if j % 10 == 0:
                    print(
                        j,
                        "of",
                        len(jobs),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    table(
        a.root / "metrics" / ("shared-" + a.mode + ".csv"),
        [dict(lock=pin, **r) for r in result],
    )


if __name__ == "__main__":
    main()
