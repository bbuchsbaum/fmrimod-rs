"""Compare non-timing outcomes to the pinned S0 run on the same platform."""
import json
import math
from pathlib import Path
import sys


def rows(directory, name):
    for line in (Path(directory) / name).read_text().splitlines():
        yield json.loads(line)


def compare(a, b, path):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(path)
        for key in a:
            if key not in {"seconds", "prepare", "fit_ms", "prepare_ms"}:
                compare(a[key], b[key], f"{path}/{key}")
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        if not math.isclose(a, b, rel_tol=2e-8, abs_tol=2e-8):
            raise ValueError(path)
    elif a != b:
        raise ValueError(path)


for name in ("fits.jsonl", "visits.jsonl"):
    compare(list(rows(sys.argv[1], name)), list(rows(sys.argv[2], name)), name)
print("PASS S0 replay including inputs, checksums, statuses, counts and sample results")
