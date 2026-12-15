"""Post hoc diagnostic for cases excluded by the four-way complete-support rule.

Recompute the full intersection on both halves. Preserve all original failures
in the separate locked comparison. No full-run evaluation enters a decision.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from analyze import table, sha, save_json, paired_stats
from analyze_shared import rows, OPTIONS, SHARED, LOCK
from metrics import angular_loss
from native import digest
from rust import stream
from shared_check import metadata, basis
from selection import image, SEED, SAMPLE

MODELS = (*OPTIONS, SHARED)


def restore(job):
    root, d, e = job
    key, i = d["panel"], d["index"]
    if key == "motor":
        with np.load(root / "motor" / (i + ".npz")) as z:
            x, tr, mask, spacing, y = z["x0"], 2.5, z["mask"], z["spacing"], z["y0"]
        fingerprint = sha(y)
    else:
        x, tr, mask, spacing, y, _, _, fingerprint = image(key, int(i))
    assert fingerprint == e["input"]
    ids = np.sort(np.random.default_rng(SEED).choice(mask.sum(), SAMPLE, replace=False))
    assert sha(ids) == d["assessment"] == e["assessment"]
    n = (len(x) - 4) // 2
    result = dict(panel=key, index=i, assessment=sha(ids), input=fingerprint)
    losses = []
    for k, (a, b) in enumerate([(0, len(x) - n), (len(x) - n, 0)]):
        raw, _, _ = stream(
            basis(x[a : a + n]),
            tr,
            mask,
            spacing,
            [(ids, y[a : a + n])],
            1,
            SAMPLE,
            n - 1,
            methods=MODELS,
            folder=root,
        )
        valid_x = basis(x[b : b + n])
        scores = np.array(
            [angular_loss(row[:, 3:], valid_x, y[b : b + n, ids]) for row in raw[0]]
        )
        ok = np.isfinite(scores).all(axis=0)
        common = int(ok.sum())
        assert common == int(d[f"common{k}"]) and common >= 0.95 * SAMPLE
        assert int(e[f"common{k}"]) == SAMPLE and np.isfinite(scores[3]).all()
        assert abs(scores[3].mean() - float(e[f"loss{k}"])) < 1.0e-8
        estimate = scores[:, ok].mean(axis=1)
        original = [float(d[f"loss{k}_" + m]) for m in OPTIONS]
        err = float(max(abs(estimate[:3] - original)))
        assert err < 1.0e-6, (key, i, err)
        losses.append([*original, float(estimate[3])])
        result[f"common{k}"] = common
        result[f"mask{k}"] = sha(ids[ok])
        result[f"max_error{k}"] = err
        for j, model in enumerate(MODELS):
            result[f"missing{k}_" + model] = int((~np.isfinite(scores[j])).sum())
            result[f"loss{k}_" + model] = float(estimate[j])
    result["method"] = MODELS[int(np.mean(losses, axis=0).argmin())]
    return result


def summarize(folder, restored):
    replay = {(r["panel"], r["index"]): r for r in restored}
    assert len(restored) == len(replay)
    original = rows(folder / "shared-choices.csv")
    data = rows(folder / "selection-loss.csv.gz")
    data.update(rows(folder / "motor.csv"))
    fits = json.loads((folder / "selection.json").read_text())["panels"]
    fits["motor"] = json.loads((folder / "motor.json").read_text())
    report = {}
    for name, choices in original.items():
        selected = []
        for index, r in choices.items():
            m = r["four"]
            if m == "failed":
                m = replay.pop((name, index))["method"]
            assert m in MODELS
            selected.append(m)
        result = {}
        for metric in (
            ("loss",) if name == "motor" else ("acf", "forecast", "null", "penalized")
        ):

            def get(m, i):
                return float(data[name][i][metric + "_" + m])

            values = np.array(
                [get(m, i) for m, i in zip(selected, choices, strict=True)]
            )
            assert np.isfinite(values).all()
            pairs = {}
            for m, rec in fits[name]["methods"].items():
                s = rec[metric]
                if m in selected or m == "selected":
                    assert s["attempts"] == s["delivered"]
                if s["attempts"] == s["delivered"]:
                    pairs[m] = paired_stats(
                        values - np.array([get(m, i) for i in choices])
                    )
            result[metric] = dict(mean=paired_stats(values), four_minus_method=pairs)
        report[name] = dict(counts=Counter(selected), scores=result)
    assert not replay
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    lock = json.loads(LOCK.read_text())
    assert all(lock[k] == v for k, v in metadata().items())
    out = a.root / "metrics"
    original = rows(out / "shared-choices.csv")
    jobs = []
    for source, added in [
        ("selection-choices", "shared-simulate"),
        ("motor-choices", "shared-motor"),
    ]:
        decisions = rows(out / (source + ".csv"))
        extra = rows(out / (added + ".csv"))
        for name, cohort in decisions.items():
            for i, d in cohort.items():
                if original[name][i]["four"] == "failed":
                    assert d["method"] in OPTIONS and extra[name][i]["lock"] == digest(
                        LOCK
                    )
                    jobs.append((a.root, d, extra[name][i]))
    print(len(jobs), "incomplete assessments to replay", flush=True)
    replay = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(pool.map(restore, jobs), 1):
            replay.append(r)
            if i % 50 == 0:
                print(i, "of", len(jobs), flush=True)
    if replay:
        table(out / "shared-support.csv", replay)
    totals = summarize(out, replay)
    save_json(
        out / "shared-support.json",
        dict(
            original=digest(LOCK),
            script=digest(__file__),
            assessments=len(replay),
            panels=totals,
        ),
    )


if __name__ == "__main__":
    main()
