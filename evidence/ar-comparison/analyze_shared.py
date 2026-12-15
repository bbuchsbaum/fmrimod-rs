"""Join an exploratory fourth option to the frozen selection study, after both runs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import tempfile
import numpy as np
from analyze import paired_stats, save_json, table
from native import ROOT, digest

LOCK = ROOT / "results/shared-inputs.json"
PRIOR = ROOT / "results/selection-inputs.json"
OPTIONS = ("adaptive", "local-AR6", "nonspatial")
SHARED = "shared-shape"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    fun = gzip.open if path.suffix == ".gz" else open
    with fun(path, "rt") as f:
        grouped = defaultdict(dict)
        for row in csv.DictReader(f):
            group = grouped[row["panel"]]
            assert row["index"] not in group
            group[row["index"]] = row
        return grouped


def pick(d, extra):
    assert d["assessment"] == extra["assessment"]
    if d["error"] or any(
        int(item[f"common{k}"]) != 256 for item in (d, extra) for k in (0, 1)
    ):
        return "failed"
    means = [sum(float(d[f"loss{k}_" + m]) for k in (0, 1)) / 2 for m in OPTIONS]
    shared = (float(extra["loss0"]) + float(extra["loss1"])) / 2
    assert np.isfinite([*means, shared]).all()
    assert d["method"] == OPTIONS[int(np.argmin(means))]
    return SHARED if shared < min(means) else d["method"]


def panel_results(report, decisions, ledger, extra, inputs, pin, metrics):
    assert list(inputs) == list(decisions) == list(ledger) == list(extra)
    choices = {}
    for i, r in extra.items():
        assert r["lock"] == pin and r["input"] == inputs[i]
        choices[i] = pick(decisions[i], r)
    results = {}
    methods = report["methods"]
    for metric in metrics:

        def available(m):
            w = methods[m][metric]
            return w["delivered"] == w["attempts"]

        def data(i, m):
            if m == "failed":
                return 1.0 if metric == "penalized" else np.nan
            return float(ledger[i][metric + "_" + m])

        losses = np.array([data(i, m) for i, m in choices.items()])
        # No substitution for missing full-run data. The fallback scalar
        # score when any site is missing is the predeclared penalty column.
        complete = all(available(m) for m in set(choices.values()) - {"failed"})
        if not complete and metric != "penalized":
            results[metric] = dict(full_support=False)
            continue
        pairs = {}
        for m in methods:
            baseline = np.array([data(i, m) for i in choices])
            pairs[m] = paired_stats(losses - baseline) if available(m) else None
        results[metric] = dict(
            full_support=True, mean=paired_stats(losses), four_minus_method=pairs
        )
    return dict(decisions=Counter(choices.values()), scores=results), choices


def score(out, dest):
    p = read(PRIOR)
    pin = digest(LOCK)
    evidence = read(LOCK)
    assert evidence["selector"] == digest(PRIOR)
    assert evidence["candidate"] == digest(ROOT / "results/candidate.json")
    assert all(digest(ROOT / f) == v for f, v in evidence["files"].items())
    assert set(evidence["checks"]) == set(p["panels"])
    for r in evidence["checks"].values():
        assert r["comparisons"] == 512 and 0.0 <= r["max_error"] < 1e-8
    assert p["assessment"] == 256 and p["count"] == 500
    merged = {}
    ledger = []
    for mode in ("simulate", "motor"):
        simulated = mode == "simulate"
        data = read(out / ("selection.json" if simulated else "motor.json"))
        assert data["lock"] == evidence["selector"]
        reports = data["panels"] if simulated else {"motor": data}
        extra = rows(out / ("shared-" + mode + ".csv"))
        methods = rows(
            out / ("selection-choices.csv" if simulated else "motor-choices.csv")
        )
        scores = rows(out / ("selection-loss.csv.gz" if simulated else "motor.csv"))
        if simulated:
            proof = rows(out / "selection-maps.csv")
            inputs = {
                k: {i: d["input"] for i, d in v.items()} for k, v in proof.items()
            }
            metrics = ["acf", "forecast", "penalized", "null"]
        else:
            stage = read(out / "motor-staged.json")["records"]
            inputs = {"motor": {r["name"]: r["arrays"]["y0"] for r in stage}}
            metrics = ["loss"]
        assert set(inputs) == set(scores) == set(reports) == set(methods) == set(extra)
        for k, items in inputs.items():
            assert len(items) == (500 if simulated else 10)
            summary, selected = panel_results(
                reports[k], methods[k], scores[k], extra[k], items, pin, metrics
            )
            merged[k] = summary
            ledger.extend(
                dict(panel=k, index=i, three=methods[k][i]["method"], four=name)
                for i, name in selected.items()
            )
    assert len(ledger) == 3510
    table(dest / "shared-choices.csv", ledger)
    save_json(dest / "shared-results.json", dict(lock=pin, panels=merged))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp:
            score(args.results, Path(tmp))
            for file in ("shared-choices.csv", "shared-results.json"):
                assert digest(args.results / file) == digest(Path(tmp) / file)
        print("Shared option verified across 3,500 maps and all ten motor participants")
    else:
        score(args.results, args.results)
