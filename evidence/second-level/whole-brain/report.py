"""Reconcile every matched output and report paired, unsmoothed costs."""
from pathlib import Path
import json
import hashlib
import sys
from statistics import median
import numpy as np
from bench import ROOT, RESULT, SYN, PUBLIC, ARMS


def load(path):
    return json.loads(path.read_text())


def dump(dest, name, value):
    (dest / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_memory():
    out = []
    for n in [30, 100]:
        original = None
        for budget in (1, 8):
            data = load(RESULT / f"prepared-{n}-{budget}.json")
            record = data["fits"]
            assert len(record) == 12 and all(x["failed"] == 0 for x in record)
            numeric = [
                [x[s] for s in ("samples", "sum", "evaluations", "zero_tau")]
                for x in record
            ]
            if original is None:
                original = numeric
            else:
                assert original == numeric
            for p in (1, 3):
                vals = [x["seconds"] for x in record if x["p"] == p]
                assert len(vals) == 6
                out.append(
                    dict(
                        n=n,
                        p=p,
                        budget=budget,
                        cold=vals[0],
                        warm=vals[1:],
                        median=median(vals[1:]),
                        peak=data["rss"],
                        threads=data["threads"],
                    )
                )
    return out


def describe(rust, peer):
    assert rust.shape == peer.shape
    p = peer[2] <= 0.05
    r = rust[2] <= 0.05
    return dict(
        k=int(p.size),
        effect_correlation=float(np.corrcoef(rust[0], peer[0])[0, 1]),
        median_abs_difference=float(np.median(abs(rust[0] - peer[0]))),
        effect_rmse=float(np.sqrt(np.mean((rust[0] - peer[0]) ** 2))),
        median_abs_p_difference=float(np.median(abs(rust[2] - peer[2]))),
        decisions_differ=int(np.count_nonzero(p != r)),
        peer_detect=int(p.sum()),
        rust_detect=int(r.sum()),
    )


def trial(folder, cell, arm, tracks, budget, i, method):
    pieces = []
    maps = []
    for track in tracks:
        key = f"{cell}-{arm}-{track}-{budget}-{i}-{method}"
        row = load(folder / (key + ".json"))
        assert (
            row["workers"] == budget and row["trial"] == i and row["method"] == method
        )
        if method == "mema" and budget == 8:
            assert row["snow"] == 8
        pieces.append(row)
        if i == 0:
            data = np.load(folder / (key + ".npy"))
            assert hashlib.sha256(data.tobytes()).hexdigest() == row["output"]
            assert np.isfinite(data).all() and 0 <= data[2].min() <= data[2].max() <= 1
            maps.append(data)
    return dict(
        seconds=sum(r["seconds"] for r in pieces),
        wall=sum(r["wall"] for r in pieces),
        rss=max(r["rss"] for r in pieces),
        fingerprints=[r["output"] for r in pieces],
    ), np.hstack(maps) if maps else None


def report(cell, arm, track, budget, methods):
    real = cell in PUBLIC
    folder = ROOT / "public" if real else RESULT
    meta = load(folder / f"inputs-{cell}-{arm}.json")
    parts = [f"part{i}" for i in range(len(meta))] if real else [track]
    size = sum(int(np.prod(m["shape"])) for m in (meta if real else [meta]))
    count = 6 if arm == "observed" else 1
    times = {}
    maps = {}
    for m in methods:
        a = [trial(folder, cell, arm, parts, budget, i, m) for i in range(count)]
        times[m] = [r[0] for r in a]
        maps[m] = a[0][1]
        assert maps[m].shape == (3, size)
        if m != "flame12":
            assert all(
                t["fingerprints"] == times[m][0]["fingerprints"] for t in times[m]
            ), (cell, m)
    summary = {}
    for m in methods:
        first = times[m][0]
        warm = times[m][1:]
        stats = dict(
            cold=first["seconds"],
            rss=max(x["rss"] for x in times[m]),
            different_hashes=len({tuple(a["fingerprints"]) for a in times[m]}),
            agreement=describe(maps["rust"], maps[m]),
        )
        if warm:
            sec = [z["seconds"] for z in warm]
            stats.update(
                median=median(sec),
                minimum=min(sec),
                maximum=max(sec),
                paired=median(
                    z["seconds"] / r["seconds"]
                    for z, r in zip(warm, times["rust"][1:], strict=True)
                ),
                launch_inclusive=median(
                    z["wall"] / r["wall"]
                    for z, r in zip(warm, times["rust"][1:], strict=True)
                ),
            )
        summary[m] = stats
    return dict(cell=cell, arm=arm, track=track, budget=budget, methods=summary), maps


def collect():
    output = []
    for cell in (*SYN, *PUBLIC):
        real = cell in PUBLIC
        track = "public" if real else "primary"
        methods = ["rust", "mema", "flame1", "spm"]
        if real:
            methods.append("flame12")
        a, reference = report(cell, "observed", track, 1, methods)
        output.append(a)
        b, multi = report(cell, "observed", track, 8, ["rust", "mema"])
        for method in multi:
            np.testing.assert_allclose(
                multi[method], reference[method], rtol=2e-6, atol=2e-6
            )
        output.append(b)
        if real:
            for arm in ARMS[1:]:
                output.append(report(cell, arm, track, 1, methods)[0])
        else:
            c, refine = report(cell, "observed", "refine", 1, ["rust", "flame12"])
            np.testing.assert_array_equal(reference["rust"], refine["rust"])
            output.append(c)
    return output


def main(dest):
    dump(dest, "memory.json", verify_memory())
    output = collect()
    dump(dest, "summary.json", output)
    for a in output:
        print(
            a["cell"],
            a["arm"],
            a["track"],
            a["budget"],
            [(k, round(v.get("paired", 0.0), 2)) for k, v in a["methods"].items()],
        )
    # Only synthetic timing receipts and descriptive public summaries.
    for folder in [RESULT, ROOT / "public"]:
        records = {
            p.stem: load(p)
            for p in sorted(folder.glob("*.json"))
            if not (folder == RESULT and p.stem.startswith(PUBLIC + ("inputs-bart",)))
        }
        dump(dest, folder.name + "-raw.json", records)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
