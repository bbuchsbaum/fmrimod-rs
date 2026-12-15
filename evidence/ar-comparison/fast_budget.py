"""Diagnose the motor FAST iteration limit without editing the locked runner.

Only the iteration cap and, for a sensitivity check, convergence tolerance
change. Preserve all failed fits. A separate output cannot enter the scores.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from analyze import save_json, sha
from metrics import angular_loss, interval
from native import ROOT, digest
from rust import REPO, stream


def diagnostic_source():
    filename = "crates/fmri-reg/examples/ar_comparison.rs"
    meta = json.loads((ROOT / "results/candidate.json").read_text())
    assert digest(REPO / filename) == meta["source"][filename]
    text = (REPO / filename).read_text()
    original = "model.estimate(map, FastOptions::default())?"
    assert text.count(original) == 1
    return text.replace(
        original,
        """model.estimate(map, FastOptions {
            max_iterations: std::env::var("FAST_STEPS").unwrap().parse().unwrap(),
            tolerance: std::env::var("FAST_TOL").unwrap().parse().unwrap(),
            ..FastOptions::default()
        })?""",
    )


def build(root, target):
    assert target.resolve() != (REPO / "target").resolve()
    with tempfile.TemporaryDirectory(dir=root) as d:
        temp = Path(d)
        shutil.copytree(REPO / "crates", temp / "crates")
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copyfile(REPO / name, temp / name)
        dest = temp / "crates/fmri-reg/examples/motor_budget.rs"
        dest.write_text(diagnostic_source())
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "-j",
                "2",
                "--all-features",
                "-p",
                "fmri-reg",
                "--example",
                "motor_budget",
                "--target-dir",
                target,
            ],
            cwd=temp,
            check=True,
        )
        return digest(dest)


def case(root, exe, entry, index):
    subject = entry["name"]
    with np.load(root / "motor" / (subject + ".npz")) as z:
        a = dict(z)
    assert {k: sha(v) for k, v in a.items()} == entry["arrays"]
    with np.load(root / "selection" / (subject + ".npz")) as z:
        assert z["token"].item() == digest(ROOT / "results/selection-inputs.json")
        assert json.loads(z["meta"].item()) == entry
        previous = json.loads(z["audit"].item())["rust"][1]["methods"]["FAST-Rust"]
        losses, tests = z["loss"][index], z["intervals"][index]
    outcomes = {}
    previous_result = None
    for name, n, tol in [
        ("original", 48, 1e-9),
        ("extended", 256, 1e-9),
        ("strict", 1024, 1e-11),
    ]:
        os.environ.update(FAST_STEPS=str(n), FAST_TOL=str(tol))
        output, info, _ = stream(
            a["x0"],
            2.5,
            a["mask"],
            a["spacing"],
            [(a["ids"], a["y0"])],
            1,
            len(a["ids"]),
            len(a["x0"]) - 1,
            methods=("FAST-Rust",),
            binary=exe,
            folder=root,
        )
        report = info[1]["methods"]["FAST-Rust"]
        stats = dict(
            steps=n,
            tolerance=tol,
            iterations=report["diagnostic"],
            error=report["error"],
            missing=report["failures"],
        )
        raw = output[0, 0]
        pred = angular_loss(raw[:, 3:], a["x1"], a["y1"])
        if name == "original":
            for k in ("diagnostic", "error", "failures"):
                assert report[k] == previous[k]
            np.testing.assert_allclose(
                pred, losses, rtol=1e-8, atol=1e-8, equal_nan=True
            )
            np.testing.assert_allclose(
                interval(raw), tests, rtol=1e-8, atol=1e-8, equal_nan=True
            )
        if report["failures"]:
            assert not np.isfinite(raw).any()
        else:
            assert np.isfinite(pred).all()
            stats.update(loss=float(pred.mean()), output=sha(raw))
            if previous_result is not None:
                stats.update(
                    max_rho_change=float(
                        np.max(abs(raw[:, 3:] - previous_result[:, 3:]))
                    ),
                    max_relative_se_change=float(
                        np.max(abs(raw[:, 1] / previous_result[:, 1] - 1.0))
                    ),
                )
                if name == "extended":
                    np.testing.assert_array_equal(previous_result, raw)
            previous_result = raw
        outcomes[name] = stats
    print(subject, [d["iterations"] for d in outcomes.values()], flush=True)
    return outcomes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--target", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    root = args.root.resolve()
    target = (args.target or root / "fast-target").resolve()
    source = build(root, target)
    exe = target / "release/examples/motor_budget"
    lock = ROOT / "results/selection-inputs.json"
    index = json.loads(lock.read_text())["methods"].index("FAST-Rust")
    stage = root / "motor/motor-staged.json"
    cohort = json.loads(stage.read_text())["records"]
    cases = {entry["name"]: case(root, exe, entry, index) for entry in cohort}
    assert len(cases) == 10
    save_json(
        root / "metrics/motor-fast-budget.json",
        dict(
            selection=digest(lock),
            original_inputs=digest(stage),
            executable=digest(exe),
            runner=source,
            script=digest(__file__),
            subjects=cases,
        ),
    )


if __name__ == "__main__":
    main()
