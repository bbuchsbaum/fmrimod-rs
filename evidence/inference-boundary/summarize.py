"""Apply the qualification gates recorded before running the simulations."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p) + z*z/(4*n))/n) / denom
    return [max(0, center-half), min(1, center+half)]


def outcomes(panel, counters, primary):
    n, m, k = panel["replicates"], counters["successes"], counters["covered"]
    assert n == 5000 and 0 <= k <= m <= n
    failure_counts = counters["failures"]
    assert sum(failure_counts.values()) == n - m
    conditional = wilson(k, m)
    fail = wilson(n - m, n)
    passed = (conditional is not None and conditional[0] >= 0.93
              and conditional[1] <= 0.97 and fail[1] <= 0.01)
    return dict(primary=primary, passed_primary_gate=passed if primary else None,
                attempted=n, delivered=m, covered=k, failure_reasons=failure_counts,
                conditional_coverage=k/m if m else None,
                conditional_coverage_wilson95=conditional, joint_delivery_and_coverage=k/n,
                joint_wilson95=wilson(k, n), failure_wilson95=fail)


def panels(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ar", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("candidate")
    args = parser.parse_args()
    ar, group = [], []
    for panel in panels(args.ar):
        assert panel["seed_base"] == 7618041
        specified = panel["specified_covariance"]
        primary = panel["scenario"] == "moderate" or (
            specified and panel["scenario"] == "persistent")
        ar.append({k: panel[k] for k in (
            "scenario", "specified_covariance", "same_feature", "phi", "original_rows",
            "retained_rows", "mean_effect_bias")} | outcomes(panel, panel, primary))
    for panel in panels(args.group):
        assert panel["seed"] == 9127519 + panel["n"]
        for method in panel["methods"]:
            primary = (
                panel["n"] == 30
                and panel["scenario"] in ("known_heterogeneous", "estimated_df20")
                and method["method"] == "PauleMandel"
                and method["inference"] == "ModifiedKnappHartung"
            )
            group.append({k: panel[k] for k in ("scenario", "n", "sampling_df")} |
                         {k: method[k] for k in ("method", "inference")} |
                         outcomes(panel, method, primary))
    assert sum(p["primary"] for p in ar) == 4
    assert sum(p["primary"] for p in group) == 2
    print(json.dumps(dict(
        candidate=args.candidate,
        input_sha256={args.ar.name: sha(args.ar), args.group.name: sha(args.group)},
        first_level=ar, group=group), indent=2))


if __name__ == "__main__":
    main()
