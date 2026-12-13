"""Predict two task runs from the first, without retuning the estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import numpy as np

import supplement
from analyze import paired_stats, save_json, sha, table
from metrics import angular_loss, METHODS, CANDIDATE
from native import fit, NATIVE, Spm, digest, ROOT, verify
from rust import stream
from rust_batch import check_lock

ALL = METHODS + supplement.METHODS


def inputs():
    return {
        p: digest(ROOT / p)
        for p in [
            "bart_test.py",
            "bart_data.py",
            "bart_cache.py",
            "bart-pairs.json",
            "BART.md",
            "results/candidate.json",
            "results/supplement.json",
            "analyze.py",
        ]
    }


def predict(folder, a):
    y, mask, spacing, ids, x = [a[k] for k in ("y0", "mask", "spacing", "ids", "x0")]
    audit = {}
    lags = 299
    assert (y.shape[0], y.shape[1]) == (300, mask.sum())
    with Spm() as spm, tempfile.TemporaryDirectory(dir=folder) as wd:
        native = fit(
            Path(wd),
            x,
            2.0,
            mask,
            spacing,
            y,
            ids,
            NATIVE,
            spm=spm,
            full=True,
            audit=audit,
            lags=lags,
        )
    rust, info, elapsed = stream(
        x, 2.0, mask, spacing, [(ids, y)], 1, len(ids), lags, folder=folder
    )
    audit.update(rust=info, rust_seconds=elapsed)
    extra, _, _ = supplement.compare(x, y, ids, mask, spacing, lags)
    rows = np.concatenate([np.stack([native[k] for k in NATIVE]), rust[0], extra])
    assert rows.shape == (len(ALL), len(ids), 302)
    # Both test designs include their own motion and event onsets.
    score = np.array(
        [
            [angular_loss(row[:, 3:], a[f"x{j}"], a[f"y{j}"]) for j in [1, 2]]
            for row in rows
        ]
    )
    audit.update(raw=sha(rows), loss=sha(score))
    return score, audit


def process(job):
    folder, receipt, key = job
    now = time.monotonic()
    name = receipt["pair"]["subject"]
    file = folder / ("prediction-" + name + ".npz")
    token = json.dumps(dict(receipt=receipt, key=key), sort_keys=True)
    if not file.exists():
        with np.load(folder / (name + ".npz")) as f:
            a = dict(f)
        assert {k: sha(v) for k, v in a.items()} == receipt["arrays"]
        assert receipt["targets"] == len(a["ids"])
        score, audit = predict(folder, a)
        temp = file.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez(f, token=token, audit=json.dumps(audit), score=score, names=ALL)
        temp.replace(file)
    with np.load(file) as f:
        assert f["token"].item() == token and tuple(f["names"]) == ALL
        audit = json.loads(f["audit"].item())
        score = f["score"]
        assert audit["loss"] == sha(score)
    assert score.shape == (len(ALL), 2, receipt["targets"])
    return name, score, audit, time.monotonic() - now


def paired(name, score):
    win = score[ALL.index(CANDIDATE)]
    rows = []
    for method, other in zip(ALL, score):
        delta = win - other
        valid = np.isfinite(other)
        common = np.isfinite(delta)

        # Both runs must contribute. Weight each equally within a person.
        def average(a):
            return (
                float(np.nanmean(a, axis=1).mean())
                if np.isfinite(a).any(axis=1).all()
                else None
            )

        rows.append(
            dict(
                subject=name,
                method=method,
                attempts=other.size,
                available=int(valid.sum()),
                common=int(common.sum()),
                run2=float(np.nanmean(other[0])) if valid[0].any() else None,
                run3=float(np.nanmean(other[1])) if valid[1].any() else None,
                loss=average(other),
                candidate_minus_method=average(delta),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    verify()
    check_lock()
    sup = json.loads((ROOT / "results/supplement.json").read_text())
    assert (
        sup["version"] == supplement.nilearn.__version__
        and sup["source"] == supplement.source()
    )
    source = inputs()
    pin = ROOT / "results/bart-inputs.json"
    if a.freeze:
        with pin.open("x") as f:
            f.write(json.dumps(source, indent=2, sort_keys=True) + "\n")
        return
    assert source == json.loads(pin.read_text())
    stage = json.loads((a.folder / "bart-staged.json").read_text())
    assert (
        stage["pairs"] == source["bart-pairs.json"]
        and stage["script"] == source["bart_data.py"]
    )
    chosen = json.loads((ROOT / "bart-pairs.json").read_text())["chosen"]
    assert len(chosen) == len(stage["records"]) == 16
    assert chosen == [r["pair"] for r in stage["records"]]
    rows = []
    diagnostics = []
    token = digest(pin)
    jobs = []
    for i, receipt in enumerate(stage["records"]):
        assert receipt["script"] == stage["script"] and receipt["index"] == i
        jobs.append((a.folder, receipt, token))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, score, audit, elapsed in pool.map(process, jobs):
            diagnostics.append(dict(subject=name, audit=audit))
            rows.extend(paired(name, score))
            print(name, score.shape, round(elapsed, 1), "seconds", flush=True)
    result = {}
    for k in ALL:
        cell = [r for r in rows if r["method"] == k]
        assert len(cell) == 16
        rec = {
            field: sum(r[field] for r in cell)
            for field in ["attempts", "available", "common"]
        }
        for field in ["loss", "candidate_minus_method", "run2", "run3"]:
            rec[field] = paired_stats(
                np.array([r[field] for r in cell if r[field] is not None])
            )
        result[k] = rec
    a.output.mkdir(parents=True, exist_ok=True)
    table(a.output / "bart.csv", rows)
    save_json(a.output / "bart-staged.json", stage)
    save_json(a.output / "bart-execution.json", dict(lock=token, subjects=diagnostics))
    save_json(a.output / "bart.json", result)


if __name__ == "__main__":
    main()
