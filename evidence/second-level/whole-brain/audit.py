"""Recompute warm paired ratios, budgets and denominators from archived receipts."""
from pathlib import Path
from statistics import median
from math import prod
import json

D = Path(__file__).resolve().parent


def read(name):
    return json.loads((D / (name + ".json")).read_text())


raw = read("cost-raw")
real = read("public-raw")
summary = read("summary")
sizes = dict(
    mean30=100000, adj30=100000, mean100=200000, adj100=200000, bart=10661, motor=6555
)
seen = set()
for row in summary:
    cell, arm, budget, track = [row[k] for k in ("cell", "arm", "budget", "track")]
    public = track == "public"
    files = real if public else raw
    info = files[f"inputs-{cell}-{arm}"]
    pieces = info if public else [info]
    n = 0
    for meta in pieces:
        assert meta.get("offset", 0) == n
        n += prod(meta["shape"])
        assert (
            meta["ids"] == pieces[0]["ids"]
            and meta["source_mask"] == pieces[0]["source_mask"]
        )
        assert meta["input_bytes"] > 0 and all(
            len(x) == 64 for x in meta["inputs"].values()
        )
    assert n == sizes[cell]
    samples = 6 if arm == "observed" else 1
    expected = ["rust", "mema"]
    if budget == 1:
        expected += ["flame1", "spm"]
        if public:
            expected.append("flame12")
    if track == "refine":
        expected = ["rust", "flame12"]
    assert set(expected) == set(row["methods"])
    seconds = {}
    for method in expected:
        sec = []
        rss = []
        for i in range(samples):
            total = 0
            for j in range(len(pieces)):
                label = f"part{j}" if public else track
                name = f"{cell}-{arm}-{label}-{budget}-{i}-{method}"
                assert name not in seen
                seen.add(name)
                r = files[name]
                assert r["trial"] == i and r["budget"] == r["workers"] == budget
                assert r["method"] == method and r["cell"] == cell and r["arm"] == arm
                assert (
                    r["wall"] >= r["seconds"] > 0
                    and r["scratch"] < 100 * 2**30
                    and r["rss"] < 16 * 2**30
                )
                assert len(r["output"]) == 64
                if method == "mema" and budget == 8:
                    assert r["snow"] == 8
                total += r["seconds"]
                rss.append(r["rss"])
            sec.append(total)
        seconds[method] = sec
        stats = row["methods"][method]
        assert stats["cold"] == sec[0] and stats["rss"] == max(rss)
        assert stats["agreement"]["k"] == n
        if samples == 6:
            assert median(sec[1:]) == stats["median"]
            assert (
                median(sec[i] / seconds["rust"][i] for i in range(1, 6))
                == stats["paired"]
            )
assert len(seen) == 348 and len(summary) == 20
memory = read("memory")
assert len(memory) == 8
for r in memory:
    a = raw[f"prepared-{r['n']}-{r['budget']}"]
    rows = [x for x in a["fits"] if x["p"] == r["p"]]
    assert [x["trial"] for x in rows] == list(range(6))
    assert all(x["failed"] == 0 and x["workers"] == r["budget"] for x in rows)
    assert median(x["seconds"] for x in rows[1:]) == r["median"]
    if r["n"] == 100 and r["budget"] == 8:
        assert r["median"] < 5
print("PASS 348 image trials, 48 prepared fits and 20 sets of map comparisons")
