"""Independent sensitivity study of one preselected oscillation, no map borrowing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import toeplitz
from scipy.special import softmax

from analyze import table, save_json, sha
from metrics import ci, qualified
from native import ROOT, digest
from rust_batch import check_lock
from simulation import TASKS, REGIMES, design, laws

sys.path.insert(0, str(ROOT.parent / "physiology-inference"))
from interval import geometry, specification, prepare, TRAIN, BANK
from physical import line, slow, pulse, Fit

DESIGNS = ("block40", "block28", "event", "slow")
CASES = REGIMES + ("peak20", "peak30", "offset", "narrow", "combined")
MODES = ("population", "with-peak")
DRAWS = 40000
CHUNK = 2000


def geom(name):
    x = design(name)
    return geometry(
        x, np.eye(x.shape[1])[-1], [len(x)], np.arange(len(x)), TASKS[name][1]
    )


def peak(g):
    w = g.c @ np.linalg.pinv(g.x)
    a = np.correlate(w, w, mode="full")[g.n - 1 :] * np.exp(-g.tr * np.arange(g.n) / 18)
    values = 2.0 * np.fft.rfft(a, 8192).real - a[0]
    i = int(np.argmax(values))
    return i / (8192 * g.tr), values[i]


def verify():
    checks = {}
    for key in DESIGNS:
        g = geom(key)
        with tempfile.TemporaryDirectory() as wd:
            path = Path(wd)
            np.savetxt(path / "design.txt", g.x)
            np.savetxt(path / "tr.txt", [g.tr])
            subprocess.run(["Rscript", ROOT / "peak.R"], cwd=path, check=True)
            oracle = np.loadtxt(path / "peak.txt")
        hz, value = peak(g)
        np.testing.assert_allclose([hz, value], oracle, atol=1.0e-11, rtol=0.0)
        checks[key] = dict(
            design=sha(g.x),
            frequency=hz,
            variance=value,
            max_error=float(np.max(np.abs(oracle - [hz, value]))),
        )
    return checks


def shapes(name, g):
    f = peak(g)[0]
    v = [toeplitz(a) for a in laws(name)]
    v += [
        g.cov(pulse(0.2, f)),
        g.cov(pulse(0.3, f)),
        g.cov(pulse(0.3, f + 0.006)),
        g.cov(line(0.45, f, 36.0, 5.0, 0.5)),
        0.75 * g.cov(pulse(0.3, f)) + 0.25 * g.cov(slow(0.60)),
    ]
    assert len(v) == len(CASES)
    return v


def fit(g, design_index, bank, mode):
    grid, paths = specification("population")
    if mode == "with-peak":
        f = peak(g)[0]
        paths.append(("peak", pulse(0.0, 0.0), pulse(0.30, f)))
        grid.extend([pulse(0.15, f), pulse(0.30, f)])
    seed = [5132162, design_index, bank]
    streams = np.random.SeedSequence(seed).spawn(2)
    z = [
        np.random.default_rng(s).standard_normal((g.n, n))
        for s, n in zip(streams, [TRAIN, BANK])
    ]
    t = time.monotonic()
    model = prepare(g, grid, paths, *z)
    print(
        DESIGNS[design_index],
        bank,
        mode,
        "prepared",
        round(time.monotonic() - t, 1),
        "s",
        flush=True,
    )
    if not model.receipt["optimizer"]["success"]:
        raise ArithmeticError((mode, model.receipt["optimizer"]))
    # Include the full calibration record in scratch. Retain the input hashes
    # and extrema in the portable report.
    rec = model.receipt
    audit = dict(
        seed=seed,
        mode=mode,
        grid=rec["grid"],
        calibration_multiplier=rec["scale"],
        training=rec["training"],
        calibration=rec["draws"],
        innovations=[sha(a) for a in z],
        optimizer=rec["optimizer"],
        critical=rec["multipliers"],
        anchors=len(rec["anchors"]),
        controlling=max(rec["anchors"], key=lambda e: e[-1]),
        largest_tail=max(e[1] for e in rec["anchors"]),
        subdivisions={k: len(a) for k, a in rec["curves"].items()},
    )
    return model, audit


def estimate(fits, oracle, y, verify_shift=False):
    # Use the one enlarged library for the common shape-specific projections.
    # Recompute the normalization over just the shapes in each fitted rule.
    m, s = oracle.evaluate(y)
    values = [np.stack([m, oracle.geom.student * s], axis=1)]
    large = fits[-1].library
    e, se, score = large.metrics(y)
    for r in fits:
        lib = r.library
        assert large.labels[: lib.j] == lib.labels
        w = softmax(score[: lib.j], axis=0)
        a = (e[: lib.j] * w).sum(axis=0)
        h = (r.scale * r.critical) @ (se[: lib.j] * w)
        if verify_shift:
            offset = oracle.unit * 2.8
            design = oracle.geom.x[:, [-1]]
            b, u, _ = r.evaluate(3.0 * (y[:, :8] + offset * design))
            np.testing.assert_allclose(
                b, 3.0 * (a[:8] + offset), atol=2.0e-10, rtol=2.0e-10
            )
            np.testing.assert_allclose(u, 3.0 * h[:8], atol=2.0e-10, rtol=2.0e-10)
        values.append(np.stack([a, h], axis=1))
    return np.stack(values, axis=1) / oracle.unit


def summarize(data, key, law, bank):
    e, h = data[..., 0], data[..., 1]
    valid = np.isfinite(data).all(axis=-1) & (h > 0)
    covered = valid & (abs(e) <= h)
    detected = valid & (abs(e + 2.8) > h)
    good, cond, joint, failure = qualified(valid, covered)
    result = []
    for j, method in enumerate(["oracle", *MODES]):
        i = valid[:, 0] & valid[:, j]
        if i.sum() < 2:
            raise ValueError("no paired fits")
        width = h[i, j].mean() / h[i, 0].mean()
        se = (h[i, j] - width * h[i, 0]) / h[i, 0].mean()
        upper = width + ci(se)[2]
        gap = ci(detected[i, 0].astype(float) - detected[i, j])
        prec = upper <= 1.25 and gap[2] <= 0.10
        paired = valid[:, 1] & valid[:, j]
        diff = ci(detected[paired, j].astype(float) - detected[paired, 1])
        row = dict(
            design=key,
            law=law,
            bank=bank,
            method=method,
            attempts=len(data),
            delivered=int(valid[:, j].sum()),
            covered=int(covered[:, j].sum()),
            conditional=cond[j, 0],
            cond_lo=cond[j, 1],
            cond_hi=cond[j, 2],
            joint=joint[j, 0],
            joint_lo=joint[j, 1],
            joint_hi=joint[j, 2],
            fail_hi=failure[j, 2],
            bias_sd=e[i, j].mean(),
            width_sd=2 * h[i, j].mean(),
            relative_width=width,
            width_hi=upper,
            power1=np.mean(abs(e[i, j] + 1) > h[i, j]),
            power=detected[i, j].mean(),
            power4=np.mean(abs(e[i, j] + 4) > h[i, j]),
            cost=gap[0],
            cost_lo=gap[1],
            cost_hi=gap[2],
            power_change=diff[0],
            change_lo=diff[1],
            change_hi=diff[2],
            coverage_pass=int(good[j] & good[0]),
            precision_pass=int(prec),
            passed=int(good[j] & good[0] & prec),
        )
        result.append(row)
    return result


def evaluate(folder, key, token):
    index = DESIGNS.index(key)
    g = geom(key)
    audits = []
    fits = []
    records = []
    for bank in range(2):
        for method in MODES:
            model, audit = fit(g, index, bank, method)
            audits.append(audit)
            fits.append(model)
            save_json(folder / f"{key}-{method}-{bank}.json", model.receipt)
    logs = []
    for j, (law, shape) in enumerate(zip(CASES, shapes(key, g))):
        seed = [5132163, index, j]
        rng = np.random.default_rng(seed)
        oracle = Fit(g, shape)
        w = np.linalg.solve(shape, g.x)
        expected = np.sqrt(g.c @ np.linalg.solve(g.x.T @ w, g.c))
        np.testing.assert_allclose(oracle.unit, expected, atol=1.0e-11)
        chol = np.linalg.cholesky(shape)
        scores = []
        for i in range(0, DRAWS, CHUNK):
            y = chol @ rng.standard_normal((g.n, CHUNK))
            scores.append(estimate(fits, oracle, y, i == 0))
        samples = np.concatenate(scores)
        assert samples.shape == (DRAWS, 5, 2)
        for b in range(2):
            records += summarize(samples[:, [0, 1 + 2 * b, 2 + 2 * b]], key, law, b)
        logs.append(
            dict(
                law=law,
                seed=seed,
                covariance=sha(shape),
                estimates=sha(samples),
                sd=expected,
            )
        )
        print(key, law, "complete", flush=True)
    save_json(
        folder / (key + ".json"),
        dict(lock=token, design=key, audit=audits, logs=logs, rows=records),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=["freeze", "run", "summarize"], required=True)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    lock = check_lock()
    pin = ROOT / "results/peak-inputs.json"
    fixed = dict(
        sources={
            s: digest(ROOT / s) for s in ["peak.py", "peak.R", "PEAK.md", "analyze.py"]
        },
        lock=lock,
        draws=DRAWS,
        chunk=CHUNK,
    )
    if a.mode == "freeze":
        with pin.open("x") as f:
            f.write(
                json.dumps(dict(fixed, checks=verify()), sort_keys=True, indent=2)
                + "\n"
            )
        return
    reference = json.loads(pin.read_text())
    assert all(reference[k] == v for k, v in fixed.items())
    token = digest(pin)
    result = {}
    outcomes = []
    for key in DESIGNS:
        assert sha(geom(key).x) == reference["checks"][key]["design"]
        path = a.folder / (key + ".json")
        if a.mode == "run" and not path.exists():
            evaluate(a.folder, key, token)
        info = json.loads(path.read_text())
        assert info["lock"] == token and info["design"] == key
        rows = info.pop("rows")
        assert len(rows) == len(CASES) * 6
        outcomes.extend(rows)
        result[key] = info
    a.output.mkdir(exist_ok=True, parents=True)
    table(a.output / "peak.csv", outcomes)
    save_json(a.output / "peak.json", result)


if __name__ == "__main__":
    main()
