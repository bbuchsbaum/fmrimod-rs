"""Score the separate forward evaluation of within-run pooling decisions."""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from analyze import finite_mean, paired_stats, save_json, sha, table
from metrics import acf_loss, forecast_loss, interval
from native import ROOT, digest
from selection import (
    ALL,
    OPTIONS,
    BATCH,
    COUNT,
    FIRST,
    PANELS,
    PEOPLE,
    SAMPLE,
    SEED,
    image,
    sources,
)

NAMES = ("selected",) + ALL


def rows(decisions, values):
    picked = np.full_like(values[:, 0], np.nan)
    for i, item in enumerate(decisions):
        if "error" in item:
            continue
        choice = item["selected"]
        assert choice in OPTIONS
        assert min(item["common"]) >= 0.95 * item["requested"]
        assert OPTIONS[np.mean(item["loss"], axis=0).argmin()] == choice
        picked[i] = values[i, ALL.index(choice)]
    return np.concatenate([picked[:, None], values], axis=1)


def decision(panel, index, item, assessment):
    base = dict(
        panel=panel,
        index=index,
        assessment=assessment,
        method=item.get("selected", "failed"),
        error=item.get("error", ""),
    )
    for j in range(2):
        base[f"common{j}"] = item.get("common", [0, 0])[j]
        for i, key in enumerate(OPTIONS):
            base[f"loss{j}_{key}"] = item["loss"][j][i] if "loss" in item else None
    return base


def aggregate(panel, keys, metrics):
    result = {}
    ledger = [dict(panel=panel, index=i) for i in keys]
    for name, values in metrics.items():
        mean = finite_mean(values, 2)
        diff = values[:, [0]] - values
        gap = finite_mean(diff, 2)
        for j, method in enumerate(NAMES):
            base = values[:, j]
            result.setdefault(method, {})[name] = dict(
                attempts=base.size,
                delivered=int(np.isfinite(base).sum()),
                common=int(np.isfinite(diff[:, j]).sum()),
                mean=paired_stats(mean[:, j]),
                selected_minus_method=paired_stats(gap[:, j]),
            )
            for i, row in enumerate(ledger):
                row[name + "_" + method] = mean[i, j]
                row["paired_" + name + "_" + method] = gap[i, j]
    return result, ledger


def summarize(folder, pin, panel):
    choices, proof = [], []
    batches = []
    keys = list(range(FIRST, FIRST + COUNT))
    for start in range(FIRST, FIRST + COUNT, BATCH):
        with np.load(folder / f"{panel}-{start:05}.npz") as a:
            assert a["token"].item() == pin and a["start"].item() == start
            x, tr, mask, spacing, y, ids, rho, ref = image(panel, start)
            assert a["inputs"][0] == ref
            assert np.array_equal(rho, a["reference"][0])
            requested = np.sort(
                np.random.default_rng(SEED).choice(mask.sum(), SAMPLE, replace=False)
            )
            assert a["assessed"].item() == sha(requested)
            decisions = json.loads(a["decisions"].item())
            raw = a["raw"]
            assert raw.shape == (BATCH, len(ALL), 54, 27) and len(decisions) == BATCH
            proof.extend(
                dict(
                    panel=panel,
                    index=start + j,
                    input=str(a["inputs"][j]),
                    outputs=sha(raw[j]),
                    truth=sha(a["reference"][j]),
                )
                for j in range(BATCH)
            )
            choices.extend(
                decision(panel, start + j, v, sha(requested))
                for j, v in enumerate(decisions)
            )
            values = rows(decisions, raw)
            truth = a["reference"][:, None]
            acf = acf_loss(values, truth)
            excess = forecast_loss(values, truth)
            test = interval(values)
            if panel not in ("smooth", "permuted"):
                test = test[:, :, ::2]
            valid = np.isfinite(test).all(axis=-1) & (test[..., 1] > 0)
            reject = np.where(valid, np.abs(test[..., 0]) > test[..., 1], np.nan)
            batches.append(
                dict(
                    acf=acf,
                    forecast=excess,
                    null=reject,
                    penalized=np.where(np.isfinite(acf), acf, 1.0),
                )
            )
    assert len({r["input"] for r in proof}) == len(choices) == COUNT
    data = {k: np.concatenate([r[k] for r in batches]) for k in batches[0]}
    performance, ledger = aggregate(panel, keys, data)
    result = dict(
        decisions=dict(Counter(r["method"] for r in choices)), methods=performance
    )
    return result, ledger, choices, proof


def motor(folder, stage, pin):
    choice, loss, proof = [], [], []
    assert len(stage["records"]) == len(PEOPLE)
    for name, entry in zip(PEOPLE, stage["records"]):
        with np.load(folder / (name + ".npz")) as a:
            assert a["token"].item() == pin and entry == json.loads(a["meta"].item())
            assert entry["name"] == name and entry["targets"] == 512
            item = json.loads(a["decision"].item())
            ids = np.sort(
                np.random.default_rng(SEED).choice(
                    entry["voxels"], SAMPLE, replace=False
                )
            )
            assert a["assessed"].item() == sha(ids)
            choice.append(decision("motor", name, item, sha(ids)))
            proof.append(
                dict(
                    subject=name,
                    native=a["native"].item(),
                    extra=a["extra"].item(),
                    loss=sha(a["loss"]),
                    intervals=sha(a["intervals"]),
                    execution=json.loads(a["audit"].item()),
                )
            )
            assert a["loss"].shape == (len(ALL), 512)
            loss.append(rows([item], a["loss"][None])[0])
    result, ledger = aggregate("motor", PEOPLE, dict(loss=np.array(loss)))
    return (
        dict(decisions=dict(Counter(r["method"] for r in choice)), methods=result),
        ledger,
        choice,
        proof,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=("simulate", "motor"), required=True)
    a = p.parse_args()
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    folder = a.root / "selection"
    lock = ROOT / "results/selection-inputs.json"
    assert json.loads(lock.read_text())["files"] == sources()
    pin = digest(lock)
    if a.mode == "motor":
        stage = json.loads((a.root / "motor/motor-staged.json").read_text())
        result, ledger, choices, proof = motor(folder, stage, pin)
        save_json(out / "motor-staged.json", stage)
        save_json(out / "motor.json", dict(lock=pin, **result))
        save_json(out / "motor-execution.json", proof)
        table(out / "motor.csv", ledger)
        table(out / "motor-choices.csv", choices)
        return
    all_maps, details, inputs = [], [], []
    report = {}
    for panel in PANELS:
        result, ledger, choices, proof = summarize(folder, pin, panel)
        report[panel] = result
        all_maps.extend(ledger)
        details.extend(choices)
        inputs.extend(proof)
        print(panel, result["decisions"], flush=True)
    save_json(out / "selection.json", dict(lock=pin, panels=report))
    table(out / "selection-choices.csv", details)
    table(out / "selection-maps.csv", inputs)
    with (out / "selection-loss.csv.gz").open("wb") as handle:
        with gzip.GzipFile(mode="wb", fileobj=handle, mtime=0) as buf:
            with io.TextIOWrapper(buf, encoding="utf8", newline="") as txt:
                dst = csv.DictWriter(
                    txt, fieldnames=list(all_maps[0]), lineterminator="\n"
                )
                dst.writeheader()
                dst.writerows(all_maps)


if __name__ == "__main__":
    main()
