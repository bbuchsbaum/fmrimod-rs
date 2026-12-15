"""Independent checks of the supplemental receipts. No native applications needed."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import t, nct

from check_study import read, csv_rows, confirm_interval
from native import ROOT, digest, NATIVE
from rust import REPO
from simulation import TASKS, REGIMES, design
from metrics import METHODS

LOCKS = ROOT / "results"
MORE = tuple(read(LOCKS / "supplement.json")["methods"])
BASE = METHODS + MORE
SELECTED = ("selected",) + BASE
OPTIONS = ("adaptive", "local-AR6", "nonspatial")
PANELS = (*TASKS, "smooth", "permuted")
PEAK = REGIMES + ("peak20", "peak30", "offset", "narrow", "combined")


def close(x, y, tol=1.0e-10):
    assert abs(x - y) <= tol, (x, y)


def compare(values, stored):
    vals = [float(a) for a in values if a is not None and a != ""]
    x = np.array(vals)
    x = x[np.isfinite(x)]
    assert len(x) == stored["n"]
    if len(x) < 2:
        assert stored["estimate"] is None
        return
    mean = sum(x) / len(x)
    se = np.linalg.norm(x - mean) / np.sqrt(len(x) * (len(x) - 1))
    close(mean, stored["estimate"])
    for level, q in [(95, 0.975), (99, 0.995)]:
        radius = t.ppf(q, len(x) - 1) * se
        close(stored["lo" + str(level)], mean - radius)
        close(stored["hi" + str(level)], mean + radius)


def pins():
    for file, member, base in [
        ("supplement", "source", ROOT),
        ("bart-inputs", None, ROOT),
        ("peak-inputs", "sources", ROOT),
        ("continuous-inputs", "files", ROOT),
        ("selection-inputs", "files", REPO),
    ]:
        data = read(LOCKS / (file + ".json"))
        for path, expected in (data[member] if member else data).items():
            assert digest(base / path) == expected, (file, path)
    control = read(LOCKS / "supplement.json")
    assert control["version"] == "0.14.1" and len(control["controls"]) == 5
    for item in control["controls"].values():
        assert item["acf"] < 1e-9 and item["coef"] < 1e-9 and item["glm"] < 1e-7
    generator = read(LOCKS / "continuous-inputs.json")["generator"]
    assert generator["max_acf"] < 1e-11 and generator["max_series"] < 1e-10
    selection = read(LOCKS / "selection-inputs.json")
    assert tuple(selection["methods"]) == BASE and tuple(selection["panels"]) == PANELS
    assert selection["count"] == 500 and selection["first"] == 10000
    for name in PANELS:
        item = selection["verification"][name]
        assert item["max_loss_error"] < 1e-6 and item["max_refit_error"] < 1e-8
    fixture = read(REPO / "crates/fmrimod/tests/fixtures/pooling.json")
    assert fixture["sha256"] == digest(REPO / fixture["source"])
    print(
        "Supplement, task data, R, selector and continuous-field source hashes verified"
    )


def check_peak(out):
    data = read(out / "peak.json")
    lock = LOCKS / "peak-inputs.json"
    plan = read(lock)
    assert plan["draws"] == 40000 and plan["lock"] == digest(LOCKS / "candidate.json")
    rows = csv_rows(out / "peak.csv")
    keys = ["design", "law", "bank", "method"]
    indexed = {tuple(r[k] for k in keys): r for r in rows}
    assert len(indexed) == len(rows) == 4 * 14 * 6
    unique = set()
    for i, task in enumerate(("block40", "block28", "event", "slow")):
        receipt = data[task]
        assert receipt["lock"] == digest(lock)
        g = design(task)
        df = len(g) - g.shape[1]
        expected_power = nct.sf(t.ppf(0.975, df), df, 2.8) + nct.cdf(
            t.ppf(0.025, df), df, 2.8
        )
        f = plan["checks"][task]["frequency"]
        assert plan["checks"][task]["max_error"] < 1e-11
        # Recover contrast variance by solving the normal equations and
        # summing the dense Gaussian covariance at the selected frequency.
        w = g @ np.linalg.solve(g.T @ g, np.eye(g.shape[1])[-1])
        u = np.arange(len(w)) * TASKS[task][1]
        h = np.subtract.outer(u, u)
        v = np.exp(-abs(h) / 18) * np.cos(2 * np.pi * f * h)
        close(w @ v @ w, plan["checks"][task]["variance"])
        assert len(receipt["audit"]) == 4
        for b in (0, 1):
            a, c = receipt["audit"][2 * b : 2 * b + 2]
            assert (
                a["seed"] == c["seed"] == [5132162, i, b]
                and a["innovations"] == c["innovations"]
            )
            assert a["mode"] == "population" and c["mode"] == "with-peak"
            assert a["grid"] == c["grid"][:-2] and "peak" in c["subdivisions"]
            for h in (a, c):
                assert (
                    h["optimizer"]["success"]
                    and h["training"] == 1536
                    and h["calibration"] == 2048
                )
                assert h["calibration_multiplier"] >= 1.0
            for trial in a["innovations"]:
                assert trial not in unique
                unique.add(trial)
        assert len(receipt["logs"]) == len(PEAK)
        for j, law in enumerate(PEAK):
            item = receipt["logs"][j]
            assert item["law"] == law and item["seed"] == [5132163, i, j]
            assert item["estimates"] not in unique
            unique.add(item["estimates"])
            for b in ["0", "1"]:

                def entry(m):
                    return indexed[task, law, b, m]

                ref = entry("oracle")
                assert (
                    int(ref["passed"])
                    and abs(float(ref["power"]) - expected_power) < 0.015
                )
                for method in ("oracle", "population", "with-peak"):
                    r = entry(method)
                    a, n, c = (int(r[k]) for k in ("delivered", "attempts", "covered"))
                    assert a == n == 40000 and 0 <= c <= n
                    close(c / a, float(r["conditional"]))
                    close(c / n, float(r["joint"]))
                    z = 1.959963984540054
                    passed = c - 0.93 * n >= z * np.sqrt(
                        n * 0.93 * 0.07
                    ) and 0.97 * n - c >= z * np.sqrt(n * 0.97 * 0.03)
                    assert passed == bool(int(r["coverage_pass"]))
                    close(float(ref["power"]) - float(r["power"]), float(r["cost"]))
                    close(
                        float(r["power"]) - float(entry("population")["power"]),
                        float(r["power_change"]),
                    )
                    close(
                        float(r["width_sd"]) / float(ref["width_sd"]),
                        float(r["relative_width"]),
                    )
                    good = float(r["cost_hi"]) <= 0.10 and float(r["width_hi"]) <= 1.25
                    assert good == bool(int(r["precision_pass"]))
                    assert (good and passed) == bool(int(r["passed"]))
    print(
        "Peak inputs, 56 independent target batches, both banks, oracle power and precision gates verified"
    )


def check_supplement(out):
    results = read(out / "supplement-results.json")
    intervals = csv_rows(out / "supplement-intervals.csv")
    public = csv_rows(out / "supplement-public.csv")
    assert len(intervals) == 5 * 5 * 54 and len(public) == 54 * 4
    for row in intervals:
        confirm_interval(row)
    for task in TASKS:
        study = read(out / (task + ".json"))
        extra = results[task]
        close(
            study["estimation"]["adaptive"]["acf"]["estimate"],
            extra["estimation"]["adaptive"]["acf"]["estimate"],
        )
        for method in ("oracle", "adaptive"):
            assert study["inference"][method] == extra["inference"][method]
        for method in MORE:
            g = [r for r in intervals if r["method"] == method and r["task"] == task]
            assert len(g) == 54
            result = extra["inference"][method]
            assert (
                sum(int(r["delivered"]) for r in g)
                == result["attempts"] - result["missing"]
            )
    for site, methods in results["public"].items():
        for key, stats in methods.items():
            part = [r for r in public if r["study"] == site and r["method"] == key]
            assert len(part) == len({r["subject"] for r in part}) == 27
            for m in ("loss", "paired", "sham"):
                compare([r[m] for r in part], stats[m])
        original = read(out / "public.json")[site]["methods"]["adaptive"]
        close(methods["adaptive"]["loss"]["estimate"], original["loss"]["estimate"])
    print("All supplementary pointwise decisions and participant aggregates verified")


def check_bart(out):
    tasks = read(ROOT / "bart-pairs.json")["chosen"]
    stage = read(out / "bart-staged.json")
    assert stage["pairs"] == digest(ROOT / "bart-pairs.json")
    assert stage["script"] == digest(ROOT / "bart_data.py")
    assert [v["pair"] for v in stage["records"]] == tasks
    execution = read(out / "bart-execution.json")
    assert execution["lock"] == digest(LOCKS / "bart-inputs.json")
    assert [v["subject"] for v in execution["subjects"]] == [
        p["subject"] for p in tasks
    ]
    assert len(tasks) == len({r["subject"] for r in tasks}) == 16
    assert len({k for r in stage["records"] for k in r["inputs"]}) == 48
    cells = csv_rows(out / "bart.csv")
    report = read(out / "bart.json")
    assert len(cells) == 16 * len(BASE) and set(report) == set(BASE)
    for k in BASE:
        rows = [r for r in cells if r["method"] == k]
        assert [r["subject"] for r in rows] == [r["subject"] for r in tasks]
        for r in rows:
            if r["loss"]:
                close(float(r["loss"]), 0.5 * (float(r["run2"]) + float(r["run3"])))
            assert (
                0
                <= int(r["common"])
                <= int(r["available"])
                <= int(r["attempts"])
                == 1024
            )
        for m in ("loss", "candidate_minus_method", "run2", "run3"):
            compare([r[m] for r in rows], report[k][m])
        for m in ("attempts", "available", "common"):
            assert sum(int(r[m]) for r in rows) == report[k][m]
    print(
        "Forty-eight BART inputs, equal test-run weighting and participant comparisons verified"
    )


def check_continuous(out):
    report = read(out / "continuous.json")
    assert report["lock"] == digest(LOCKS / "continuous-inputs.json")
    inputs = csv_rows(out / "continuous-inputs.csv")
    assert len(inputs) == 1000 and len({row["output"] for row in inputs}) == 1000
    assert all(r["smooth"] != r["permuted"] for r in inputs)
    groups = defaultdict(list)
    with gzip.open(out / "continuous-maps.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            groups[row["layout"], row["method"]].append(row)
    assert len(groups) == len(BASE) * 3
    for (layout, method), rows in groups.items():
        assert list(map(int, (r["index"] for r in rows))) == list(range(1000))
        for key in ("acf", "ar6", "forecast6", "forecast12", "null", "penalty"):
            result = report["scores"][layout][method][key]
            assert (
                0
                <= result["common"]
                <= result["available"]
                <= result["attempts"]
                == 54000
            )
            compare([r[key] for r in rows], result["absolute"])
            compare(
                [r["paired_" + key] for r in rows], result["candidate_minus_method"]
            )
            if (
                layout == "permuted_minus_smooth"
                and result["available"] == result["attempts"]
            ):
                base = report["scores"]
                close(
                    result["absolute"]["estimate"],
                    base["permuted"][method][key]["absolute"]["estimate"]
                    - base["smooth"][method][key]["absolute"]["estimate"],
                )
                if method in ("AFNI", "REML", "REML-wide", "voxel-AR6"):
                    assert max(abs(float(r[key])) for r in rows) < 1.0e-7, (method, key)
    print(
        "Continuous AR pairs, across-layout differences and target-only negative controls verified"
    )


def check_choices(ledger, choices, reported, keys, metrics):
    assert len(ledger) == len(choices) == len(keys)
    assert [r["index"] for r in choices] == [r["index"] for r in ledger] == keys
    assert Counter(r["method"] for r in choices) == reported["decisions"]
    for d, r in zip(choices, ledger):
        if d["error"]:
            assert d["method"] == "failed"
            for m in metrics:
                if m != "penalized":
                    assert np.isnan(float(r[m + "_selected"]))
        else:
            assert int(d["common0"]) >= 244 and int(d["common1"]) >= 244

            def loss(k):
                return float(d["loss0_" + k]) + float(d["loss1_" + k])

            assert d["method"] == min(OPTIONS, key=loss)
            for m in metrics:
                assert r[m + "_selected"] == r[m + "_" + d["method"]]
    for k in SELECTED:
        for m in metrics:
            stats = reported["methods"][k][m]
            compare([r[m + "_" + k] for r in ledger], stats["mean"])
            compare(
                [r["paired_" + m + "_" + k] for r in ledger],
                stats["selected_minus_method"],
            )


def check_selection(out):
    report = read(out / "selection.json")
    proof = csv_rows(out / "selection-maps.csv")
    decisions = csv_rows(out / "selection-choices.csv")
    assert report["lock"] == digest(LOCKS / "selection-inputs.json")
    assert len(proof) == len(decisions) == 3500
    assert len({r["input"] for r in proof}) == 3500
    keys = list(map(str, range(10000, 10500)))
    by_panel = defaultdict(list)
    with gzip.open(out / "selection-loss.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            by_panel[row["panel"]].append(row)
    for name in PANELS:
        check_choices(
            by_panel[name],
            [r for r in decisions if r["panel"] == name],
            report["panels"][name],
            keys,
            ("acf", "forecast", "null", "penalized"),
        )
    if (out / "shared-support.json").is_file() or out.resolve() == LOCKS.resolve():
        replay = read(out / "shared-support.json")
        assert replay["script"] == digest(ROOT / "shared_support.py")
        assert replay["original"] == digest(LOCKS / "shared-inputs.json")
        missing = {
            (r["panel"], r["index"])
            for r in csv_rows(out / "shared-choices.csv")
            if r["four"] == "failed"
        }
        recovery = csv_rows(out / "shared-support.csv") if missing else []
        assert len(missing) == len(recovery) == replay["assessments"]
        assert {(r["panel"], r["index"]) for r in recovery} == missing
        for rec in recovery:
            for k in ("0", "1"):
                assert 244 <= int(rec["common" + k]) <= 256
                assert (
                    0 <= float(rec["max_error" + k]) < 1e-6
                    and len(rec["mask" + k]) == 64
                )
        print(
            "Verified separate support diagnostic for",
            len(recovery),
            "incomplete assessments",
        )
    print("Fresh map assignments, independent units and paired losses verified")


def check_motor(out):
    report = read(out / "motor.json")
    stage = read(out / "motor-staged.json")
    assert report["lock"] == digest(LOCKS / "selection-inputs.json")
    assert stage["pairs"] == digest(ROOT / "motor-pairs.json") and stage[
        "script"
    ] == digest(ROOT / "motor_data.py")
    files = read(ROOT / "motor-pairs.json")
    for r in stage["records"]:
        assert len(r["inputs"]) == 2 and all(
            files[k] == v for k, v in r["inputs"].items()
        )
        assert 0.0 <= r["dice"] <= 1.0 and -1.0 <= r["mean_correlation"] <= 1.0
    keys = [f"sub-{i:02d}" for i in range(1, 11)]
    assert [r["name"] for r in stage["records"]] == keys
    check_choices(
        csv_rows(out / "motor.csv"),
        csv_rows(out / "motor-choices.csv"),
        report,
        keys,
        ("loss",),
    )
    print("All ten motor assignments and test-retest paired scores verified")
    if (out / "motor-fast-budget.json").is_file() or out.resolve() == LOCKS.resolve():
        check_budget(out)


def check_r(out):
    extra = read(out / "supplement-results.json")
    files = ["native-inputs.json", "candidate.json", "supplement.json"]
    locks = [digest(LOCKS / name) for name in files]
    for key in ("block40", "block28"):
        r = read(out / (key + "-r.json"))
        assert r["design"] == key and r["maps"] == 5000 and r["locks"] == locks
        assert r["r"] == digest(ROOT / "recheck.R") and r["script"] == digest(
            ROOT / "recheck.py"
        )
        report = read(out / (key + ".json"))["inference"]
        for m in MORE:
            report[m] = extra[key]["inference"][m]
        assert r["endpoint_cells"] == 54 * len(report)
        assert r["interval_attempts"] == 5000 * 54 * len(report)
        assert r["acf_attempts"] == 5000 * 54 * len(BASE)
        assert set(r["max_error"]) == {
            "autocorrelation",
            "paired_gap",
            "width",
            "wilson",
        }
        assert all(0.0 <= v < 1e-10 for v in r["max_error"].values())
        assert r["coverage"] == {k: d["cell_passes"] for k, d in report.items()}
        assert r["with_power"] == {
            k: d["coverage_and_power"] for k, d in report.items()
        }
    reference = read(out / "primary.json")
    public = read(out / "public.json")
    rows = csv_rows(out / "decisions.csv")
    paired = {(row["endpoint"], row["method"]): row for row in rows}
    assert set(public) == {"ds003673", "ds003592"}
    assert len(rows) == len(paired) == 15
    for site in ("primary", *public):
        data = reference if site == "primary" else public[site]
        gate = "meets_simulation_gate" if site == "primary" else "meets_public_gate"
        for m in (*NATIVE, "REML"):
            row = paired[site, m]
            d = data["methods"][m]["paired"]
            assert int(row["n"]) == d["n"] == (10000 if site == "primary" else 27)
            assert row["leads"] == str(data[gate]).upper()
            close(float(row["difference"]), d["estimate"])
            for field in ("lo95", "hi95", "lo99", "hi99"):
                close(float(row[field]), d[field])
    print(
        "Independent R scores, coverage and power decisions and all 15 lead comparisons agree"
    )


def check_budget(out):
    from hashlib import sha256
    from fast_budget import diagnostic_source

    result = read(out / "motor-fast-budget.json")
    assert result["selection"] == digest(LOCKS / "selection-inputs.json")
    assert result["original_inputs"] == digest(out / "motor-staged.json")
    assert result["script"] == digest(ROOT / "fast_budget.py")
    assert result["runner"] == sha256(diagnostic_source().encode()).hexdigest()
    audit = read(out / "motor-execution.json")
    people = {
        z["subject"]: z["execution"]["rust"][1]["methods"]["FAST-Rust"] for z in audit
    }
    assert set(people) == set(result["subjects"]) and len(people) == 10
    for k, items in result["subjects"].items():
        original = items["original"]
        assert original["missing"] == people[k]["failures"]
        assert original["error"] == people[k]["error"]
        assert original["iterations"] == people[k]["diagnostic"]
        for name, cap, tol in [
            ("original", 48, 1e-9),
            ("extended", 256, 1e-9),
            ("strict", 1024, 1e-11),
        ]:
            fit = items[name]
            assert fit["steps"] == cap and fit["tolerance"] == tol
            if fit["error"]:
                assert fit["missing"] == 512 and fit["iterations"] is None
            else:
                assert fit["missing"] == 0 and np.isfinite(fit["loss"])
                assert 0 <= fit["iterations"] < cap
        if original["missing"] == 0:
            assert items["extended"]["output"] == original["output"]
            assert items["extended"]["iterations"] == original["iterations"]
    print("Matched all ten original FAST diagnostics and unchanged completed outputs")


def check_cost(out):
    report = read(out / "cost.json")
    assert report["settings"]["candidate"] == digest(LOCKS / "candidate.json")
    assert report["settings"]["source"] == digest(ROOT / "cost.py")
    assert (
        report["settings"]["runner"]
        == read(LOCKS / "candidate.json")["binaries"]["ar_comparison"]
    )
    assert report["geometry"]["shape"] == [50, 50, 20]
    methods = (*NATIVE, "REML", "local-AR6", "FAST-Rust", "adaptive")
    obs = report["measurements"]
    assert len(obs) == 24
    for method in methods:
        rows = [r for r in obs if r["method"] == method]
        assert {r["rep"] for r in rows} == {0, 1, 2}
        assert all(
            r["input_x"] == report["geometry"]["x"]
            and r["input_y"] == report["geometry"]["y"]
            for r in rows
        )
        assert all(
            r["elapsed_s"] > 0 and r["driver_rss_mib"] > 0 and r["child_rss_mib"] > 0
            for r in rows
        )
        assert len({r["delivered"] for r in rows}) == 1
    print("All eight timed configurations delivered three matched repeats")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    tests = {
        "peak": check_peak,
        "supplement": check_supplement,
        "bart": check_bart,
        "continuous": check_continuous,
        "selection": check_selection,
        "motor": check_motor,
        "cost": check_cost,
        "r": check_r,
    }
    p.add_argument("--only", choices=list(tests))
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    pins()
    for key, fn in tests.items():
        if not args.only or args.only == key:
            fn(args.results)
