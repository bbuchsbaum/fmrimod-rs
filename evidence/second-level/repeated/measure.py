"""Paired S0 and S5 repeated fits. Arguments are the two release binaries and output directory."""
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import os

old, new, dest = sys.argv[1:]
out = Path(dest)
out.mkdir(exist_ok=True)
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"


def measure(exe, reps):
    proc = subprocess.run(
        ["/usr/bin/time", "-l", exe, str(reps)],
        capture_output=True,
        text=True,
        check=True,
    )
    rss = int(re.search(r"(\d+)\s+maximum resident set size", proc.stderr).group(1))
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(rows) != 8 or any(
        r["successes"] + sum(r["failures"].values()) != reps for r in rows
    ):
        raise ValueError("incorrect denominator")
    return rows, rss, proc.stdout


records = []
for i in range(6):
    for phase in ("base", "balanced") if i % 2 == 0 else ("balanced", "base"):
        rows, rss, raw = measure(old if phase == "base" else new, 50)
        if i == 0:
            if phase == "base":
                before = [r.copy() for r in rows]
            else:
                (out / "visits.jsonl").write_text(raw)
                for a, b in zip(before, rows, strict=True):
                    if (a["scenario"], a["subjects"]) != (b["scenario"], b["subjects"]):
                        raise ValueError("layouts differ")
                    for x, y in zip(a["samples"], b["samples"], strict=True):
                        if x["y"] != y["y"] or x["replicate"] != y["replicate"]:
                            raise ValueError("unpaired inputs")
                        for key in ("g", "beta", "covariance", "eta", "objective"):
                            for u, v in zip(
                                *[
                                    r[key] if isinstance(r[key], list) else [r[key]]
                                    for r in (x, y)
                                ],
                                strict=True,
                            ):
                                if abs(u - v) > 2e-5 * (1 + abs(u)):
                                    raise ValueError((key, u, v))
        for r in rows:
            del r["samples"]
        records.append(dict(trial=i, method=phase, rss=rss, cases=rows))
(out / "timing.json").write_text(json.dumps(records, indent=2) + "\n")
for method in ("base", "balanced"):
    runs = [r for r in records if r["method"] == method and r["trial"] > 0]
    print(method, "median peak RSS bytes", statistics.median(r["rss"] for r in runs))
    for cases in zip(*(r["cases"] for r in runs), strict=True):
        first = cases[0]
        print(
            first["subjects"],
            first["scenario"],
            "delivered",
            first["successes"],
            "of 50, median ms/attempt",
            round(statistics.median(c["fit_ms"] / 50 for c in cases), 5),
        )
_, _, raw = measure(new, 1000)
(out / "development.jsonl").write_text(raw)
