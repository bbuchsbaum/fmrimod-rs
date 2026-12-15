"""Exploratory re-use of the frozen within-run selector on previously seen cohorts.

Run 'choose' before 'score'. The chooser reads only first-run arrays. Its
inputs and decisions are verified again when joined to full-mask predictions.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
from analyze import paired_stats, save_json, sha, table
from native import ROOT, digest

LOCK = ROOT / "results/selection-inputs.json"
OPTIONS = ("adaptive", "local-AR6", "nonspatial")
BART = "ds000001"
SIZES = {"ds003673": 27, "ds003592": 27, BART: 16}
CHOICES = "pooling-replay-choices.json"


def read(path):
    return json.loads(path.read_text())


def subjects(out):
    for i, r in enumerate(read(out / "staged.json")["records"]):
        yield r["source"]["study"], r["source"]["subject"], i, r
    for i, r in enumerate(read(out / "bart-staged.json")["records"]):
        yield BART, r["pair"]["subject"], i, r


def choose(root, out, rest_archive):
    from bart_data import TR
    from public_test import N, SEED as PUBLIC_SEED
    from selection import selection, EXECUTABLE, sources, OPTIONS as order
    from simulation import task

    lock = read(LOCK)
    assert order == OPTIONS and lock["files"] == sources()
    assert lock["executable"] == digest(EXECUTABLE)
    provenance = dict(selector=digest(LOCK), script=digest(__file__))
    checkpoints = root / "replay"
    checkpoints.mkdir(exist_ok=True)
    choices = []
    with tarfile.open(rest_archive, "r:") if rest_archive else nullcontext() as archive:
        for study, subject, i, r in subjects(out):
            name = study + "-" + subject
            path = checkpoints / (name + ".json")
            if path.exists():
                saved = read(path)
                assert saved["pins"] == provenance
                choices.append(saved["record"])
                continue
            if study == BART:
                source = root / "bart" / (subject + ".npz")
            else:
                source = Path("public") / (name + ".npz")
                if archive is not None:
                    with archive.extractfile(str(source)) as member:
                        source = io.BytesIO(member.read())
                else:
                    source = root / source
            with np.load(source) as a:
                # Do not unpack second-run images or motion parameters.
                keys = ("mask", "spacing", "y0", "x0" if study == BART else "motion0")
                first = {k: a[k] for k in keys}
            assert all(sha(v) == r["arrays"][k] for k, v in first.items())
            train = first["y0"]
            if study == BART:
                tr, x = TR, first["x0"]
            else:
                tr = r["tr"]
                x = task(
                    N,
                    tr,
                    28.0 if tr == 1 else 40.0,
                    [PUBLIC_SEED + 1, i],
                    motion=first["motion0"],
                )
                shift = max(0.0, 1.0 - float(train.min()))
                if shift:
                    train = train + np.float32(shift)
            (decision,), ids = selection(
                x, tr, first["mask"], first["spacing"], [train]
            )
            record = dict(
                study=study,
                subject=subject,
                index=i,
                x=sha(x),
                train=sha(train),
                assessed=sha(ids),
                decision=decision,
            )
            save_json(path, dict(pins=provenance, record=record))
            choices.append(record)
            print(len(choices), name, decision.get("selected", "failed"), flush=True)
    assert Counter(r["study"] for r in choices) == SIZES
    save_json(out / CHOICES, dict(**provenance, options=OPTIONS, records=choices))


def predictions(out, methods):
    scores = defaultdict(dict)
    for path in ["public.csv", "supplement-public.csv", "bart.csv"]:
        with (out / path).open() as f:
            for row in csv.DictReader(f):
                method = row["method"]
                if method not in methods:
                    continue
                if path == "bart.csv":
                    assert (
                        row["attempts"] == row["available"] == row["common"] == "1024"
                    )
                else:
                    assert (
                        row["targets"]
                        == row["predictions"]
                        == row.get("common", row["paired"])
                        == "512"
                    )
                person = scores[(row.get("study", BART), row["subject"])]
                score = float(row.get("mean_loss", row.get("loss")))
                assert np.isfinite(score)
                if method in person:
                    assert path == "supplement-public.csv" and method == "adaptive"
                    assert abs(person[method] - score) < 1e-12
                else:
                    person[method] = score
    assert len(scores) == sum(SIZES.values()) and all(
        set(s) == set(methods) for s in scores.values()
    )
    return scores


def score(out, dest):
    choices = read(out / CHOICES)
    assert choices["selector"] == digest(LOCK) and choices["script"] == digest(__file__)
    assert tuple(choices["options"]) == OPTIONS
    lock = read(LOCK)
    methods = lock["methods"]
    scores = predictions(out, methods)
    execution = {r["pair_id"]: r for r in read(out / "public-execution.json")}
    ledger = []
    for (study, subject, i, staged), r in zip(
        subjects(out), choices["records"], strict=True
    ):
        assert (r["study"], r["subject"], r["index"]) == (study, subject, i)
        if study == BART:
            assert (
                r["x"] == staged["arrays"]["x0"]
                and r["train"] == staged["arrays"]["y0"]
            )
        else:
            audit = execution[study + "-" + subject]
            assert (i, r["x"], r["train"]) == (
                audit["index"],
                audit["x"],
                audit["train"],
            )
        sample = lock["assessment"]
        ids = np.random.default_rng(lock["seed"]).choice(
            staged["voxels"], sample, replace=False
        )
        assert r["assessed"] == sha(np.sort(ids))
        person = scores.pop((study, subject))
        d = r["decision"]
        chosen = d.get("selected", "failed")
        if "error" not in d:
            assert d["requested"] == sample and min(d["common"]) >= 0.95 * sample
            a, b = d["loss"]
            assert len(a) == len(b) == 3 and np.isfinite([a, b]).all()
            assert chosen == OPTIONS[min(range(3), key=lambda j: a[j] + b[j])]
        else:
            assert chosen == "failed"
        ledger.append(
            dict(
                study=study,
                subject=subject,
                chosen=chosen,
                selected=person.get(chosen),
                **person,
            )
        )
    assert not scores and Counter(r["study"] for r in ledger) == SIZES
    result = {}
    for study in SIZES:
        rows = [r for r in ledger if r["study"] == study]
        counts = Counter(r["chosen"] for r in rows)
        pairs = {}
        for m in methods:
            delta = np.array(
                [r["selected"] - r[m] for r in rows if r["selected"] is not None]
            )
            stats = paired_stats(delta)
            pairs[m] = dict(
                **{k: stats[k] for k in ["n", "estimate", "lo95", "hi95"]},
                better=int(sum(delta < 0)),
                worse=int(sum(delta > 0)),
                tied=int(sum(delta == 0)),
            )
        result[study] = dict(decisions=counts, selected_minus_method=pairs)
    table(dest / "pooling-replay.csv", ledger)
    save_json(
        dest / "pooling-replay.json",
        dict(choices=digest(out / CHOICES), cohorts=result),
    )


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("choose", "score", "verify"))
    p.add_argument("results", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--rest-archive", type=Path)
    a = p.parse_args()
    if a.mode == "choose":
        assert a.root
        choose(a.root, a.results, a.rest_archive)
    elif a.mode == "score":
        score(a.results, a.results)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            score(a.results, Path(tmp))
            for ext in ["csv", "json"]:
                name = "pooling-replay." + ext
                assert digest(Path(tmp) / name) == digest(a.results / name)
        print(
            "Verified 70 single-run choices and paired scores across 17 fitted methods"
        )


if __name__ == "__main__":
    main()
