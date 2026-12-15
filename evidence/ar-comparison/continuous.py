"""Stress tests with continuous local AR parameters and identical target data."""
import argparse
import gzip
import csv
import io
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from analyze import sha, paired_stats, save_json, table, finite_mean
from continuous_data import X, MASK, SPACING, TR, SEED, SITES, P, draw, check_generator
from metrics import acf_loss, forecast_loss, interval, METHODS, CANDIDATE
from native import ROOT, NATIVE, Spm, digest, fit, verify
from native_batch import metadata
from rust import stream
from rust_batch import check_lock
import supplement

COUNT = 1000
BATCH = 10
ALL = METHODS + supplement.METHODS
LAYOUTS = ("smooth", "permuted")
SCORES = ("acf", "ar6", "forecast6", "forecast12", "null", "penalty")
WIN = ALL.index(CANDIDATE)


def source():
    verify()
    check_lock()
    assert json.loads((ROOT / "results/native-inputs.json").read_text()) == json.loads(
        json.dumps(metadata())
    )
    sup = json.loads((ROOT / "results/supplement.json").read_text())
    assert (
        sup["version"] == supplement.nilearn.__version__
        and sup["source"] == supplement.source()
    )
    return {
        p: digest(ROOT / p)
        for p in [
            "continuous_data.py",
            "continuous.py",
            "continuous.R",
            "CONTINUOUS.md",
            "analyze.py",
            "results/candidate.json",
            "results/supplement.json",
        ]
    }


def fits(folder, pairs):
    # Exact same arrays and target ordering for all methods. The compiled
    # runner gets no map labels or reference parameters.
    images = [(m.ids, y) for m in pairs for y in m.images]
    rust, _, _ = stream(
        X, TR, MASK, SPACING, images, len(images), SITES, 24, folder=folder
    )
    rows = []
    with Spm() as spm:
        for i, (ids, y) in enumerate(images):
            with tempfile.TemporaryDirectory(dir=folder) as nd:
                values = fit(Path(nd), X, TR, MASK, SPACING, y, ids, NATIVE, spm)
            extras, _, _ = supplement.compare(X, y, ids, MASK, SPACING, 24)
            rows.append(
                np.concatenate([np.stack([values[m] for m in NATIVE]), rust[i], extras])
            )
    raw = np.stack(rows)
    return raw.reshape(len(pairs), len(LAYOUTS), len(ALL), SITES, 27)


def metrics(raw, rho, phi):
    # The unknown AR coefficient of interest is the six-lag prediction rule.
    mse = acf_loss(raw, rho)
    cost = forecast_loss(raw, rho, order=P)
    cost12 = forecast_loss(raw, rho)
    pred = np.full((*cost.shape, P), np.nan)
    past = np.abs(np.subtract.outer(np.arange(P), np.arange(P)))
    ok = np.isfinite(cost)
    est = np.concatenate([np.ones((ok.sum(), 1)), raw[ok][:, 3 : 3 + P]], axis=-1)
    pred[ok] = np.linalg.solve(est[:, past], est[:, 1:, None])[..., 0]
    coeff = np.mean((pred - phi) ** 2, axis=-1)
    b = interval(raw)
    rejection = np.where(
        np.isfinite(b).all(axis=-1) & (b[..., 1] > 0.0),
        np.abs(b[..., 0]) > b[..., 1],
        np.nan,
    )
    return np.stack(
        [mse, coeff, cost, cost12, rejection, np.where(np.isfinite(mse), mse, 1.0)],
        axis=-1,
    )


def process(job):
    folder, token, start = job
    file = folder / f"continuous-{start:04}.npz"
    if file.exists():
        with np.load(file) as a:
            assert a["lock"].item() == token and a["start"].item() == start
        return False
    pairs = [draw(k) for k in range(start, start + BATCH)]
    raw = fits(folder, pairs)
    temp = file.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(
            f,
            raw=raw,
            rho=np.array([m.rho for m in pairs]),
            phi=np.array([m.phi for m in pairs]),
            lock=token,
            start=start,
            inputs=[m.fingerprint() for m in pairs],
        )
    temp.replace(file)
    return True


def controls(folder):
    generator = check_generator()
    pair = draw(1, True)
    thumb = pair.fingerprint()
    raw = fits(folder, [pair])[0]
    assert pair.fingerprint() == thumb
    # Hardware and float32 provider fits may differ at rounding level. The
    # stationary per-voxel searches receive the exact same target series.
    for k in ["REML", "REML-wide", "AFNI", "voxel-AR6"]:
        j = ALL.index(k)
        np.testing.assert_allclose(raw[0, j], raw[1, j], atol=2.0e-6, rtol=2.0e-6)
    ideal = np.column_stack([np.ones((SITES, 3)), pair.rho[:, 1:]])
    tests = metrics(ideal, pair.rho, pair.phi)
    assert np.abs(tests[:, :4]).max() < 1.0e-20
    vals = metrics(raw, pair.rho, pair.phi)
    assert np.isfinite(vals).all()
    return dict(
        generator=generator, verification=thumb, output=sha(raw), shape=raw.shape
    )


def summarize(folder, output, token):
    output.mkdir(parents=True, exist_ok=True)
    checks, logs = [], []
    for i in range(0, COUNT, BATCH):
        with np.load(folder / f"continuous-{i:04}.npz") as a:
            assert a["lock"].item() == token and a["start"].item() == i
            raw = a["raw"]
            ids = a["inputs"]
            assert raw.shape == (BATCH, 2, len(ALL), SITES, 27) and ids.shape == (
                BATCH,
                5,
            )
            assert np.all(ids[:, 3] != ids[:, 4])
            for k, label in enumerate(ids):
                logs.append(
                    dict(
                        index=i + k,
                        ids=label[0],
                        coefficients=label[1],
                        acf=label[2],
                        smooth=label[3],
                        permuted=label[4],
                        output=sha(raw[k]),
                    )
                )
            checks.append(
                metrics(raw, a["rho"][:, None, None], a["phi"][:, None, None])
            )
    assert len({item["smooth"] for item in logs}) == COUNT
    a = np.concatenate(checks)
    table(output / "continuous-inputs.csv", logs)
    rows = []
    scores = {}
    for k, name in enumerate((*LAYOUTS, "permuted_minus_smooth")):
        # Form each within-location difference before averaging within a map.
        z = a[:, k] if k < 2 else a[:, 1] - a[:, 0]
        d = z[:, [WIN]] - z
        mean = finite_mean(z, 2)
        gap = finite_mean(d, 2)
        scores[name] = {}
        for j, key in enumerate(ALL):
            result = {}
            for t, metric in enumerate(SCORES):
                val = z[:, j, :, t]
                valid = np.isfinite(val)
                common = np.isfinite(d[:, j, :, t])
                result[metric] = dict(
                    attempts=val.size,
                    available=int(valid.sum()),
                    common=int(common.sum()),
                    absolute=paired_stats(mean[:, j, t]),
                    candidate_minus_method=paired_stats(gap[:, j, t]),
                )
            scores[name][key] = result
            for i in range(COUNT):
                row = dict(layout=name, method=key, index=i)
                row.update({m: mean[i, j, h] for h, m in enumerate(SCORES)})
                row.update({"paired_" + m: gap[i, j, h] for h, m in enumerate(SCORES)})
                rows.append(row)
    with (output / "continuous-maps.csv.gz").open("wb") as f:
        with gzip.GzipFile(mode="wb", fileobj=f, mtime=0) as buf:
            with io.TextIOWrapper(buf, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(
                    text, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
    save_json(output / "continuous.json", dict(lock=token, scores=scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=("freeze", "run", "summarize"), required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    files = source()
    pin = ROOT / "results/continuous-inputs.json"
    if a.mode == "freeze":
        result = controls(a.folder)
        result.update(files=files, count=COUNT, batch=BATCH, seed=SEED, methods=ALL)
        with pin.open("x") as f:
            f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(result["generator"], flush=True)
        return
    record = json.loads(pin.read_text())
    assert record["files"] == files and tuple(record["methods"]) == ALL
    token = digest(pin)
    if a.mode == "run":
        jobs = [(a.folder, token, i) for i in range(0, COUNT, BATCH)]
        now = time.monotonic()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for n, done in enumerate(pool.map(process, jobs), 1):
                if done:
                    print(
                        n * BATCH,
                        "of",
                        COUNT,
                        "pairs",
                        round(time.monotonic() - now, 1),
                        "s",
                        flush=True,
                    )
    summarize(a.folder, a.output, token)


if __name__ == "__main__":
    main()
