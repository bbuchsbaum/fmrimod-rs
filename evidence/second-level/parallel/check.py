from pathlib import Path
import math
import statistics
import json

d = Path(__file__).resolve().parent


def rows(key):
    return [
        json.loads(line) for line in (d / (key + ".jsonl")).read_text().splitlines()
    ]


for stage in ("baseline", "scalar", "parallel"):
    a = rows(stage)
    for ref, b in zip(rows("baseline"), a, strict=True):
        for name in ("failed", "zero_tau", "method", "n", "p", "features", "trial"):
            assert ref[name] == b[name]
        for x, y in zip(
            [ref["sum"]] + [z[1] for z in ref["samples"]],
            [b["sum"]] + [z[1] for z in b["samples"]],
            strict=True,
        ):
            assert all(
                math.isclose(i, j, rel_tol=2e-8, abs_tol=2e-8)
                for i, j in zip(x, y, strict=True)
            )
    for row in a[::4]:
        sec = statistics.median(
            x["seconds"]
            for x in a
            if x["p"] == row["p"] and x["method"] == row["method"] and x["trial"] > 0
        )
        print(
            stage,
            row["method"],
            row["p"],
            row["allocations"],
            row["evaluations"],
            round(sec * 1000, 2),
            round(10000 / sec),
        )
    print("peak RSS", (d / (stage + ".rss")).read_text().strip())
for name in ["auto", "disabled"]:
    print(
        name,
        statistics.median(
            v["seconds"]
            for v in json.loads((d / "simd.json").read_text())
            if v["variant"] == name and v["trial"] > 0
        ),
    )
