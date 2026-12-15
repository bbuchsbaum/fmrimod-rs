"""Replay the module review against an isolated export of the audited commit."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PIN = "c16c254873c9dbf702b1ce98122863329bc78c80"
HERE = Path(__file__).resolve().parent


def prepare(work):
    work.mkdir()
    with tempfile.TemporaryFile() as tar:
        subprocess.run(
            ["git", "archive", PIN], cwd=HERE.parents[1], stdout=tar, check=True
        )
        tar.seek(0)
        subprocess.run(["tar", "xf", "-"], cwd=work, stdin=tar, check=True)
    for name in ["data", "design", "hrf", "splines", "group"]:
        tests = work / "crates" / ("fmri-" + name) / "tests"
        tests.mkdir(exist_ok=True)
        probe = "review_null.rs" if name == "group" else "audit.rs"
        shutil.copyfile(HERE / (name + ".rs"), tests / probe)
        if name in ["data", "design"]:
            shutil.copyfile(HERE / (name + "_speed.rs"), tests / "review_speed.rs")
    tests = work / "crates/fmrimod/tests"
    helpers = (tests / "compcor.rs").read_text().split("fn close(")[0]
    (tests / "review_rank.rs").write_text(
        "#![allow(unused_imports)]\n" + helpers + (HERE / "rank.rs").read_text()
    )
    subprocess.run([sys.executable, HERE / "make_cache.py"], cwd=work, check=True)


def replay(work):
    prepare(work)
    env = dict(
        os.environ,
        RAYON_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        CARGO_INCREMENTAL="0",
    )
    subprocess.run(
        ["Rscript", "--vanilla", HERE / "reference.R"], cwd=work, env=env, check=True
    )
    subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--workspace",
            "--locked",
            "--all-features",
            "-j",
            "4",
            "--test",
            "audit",
            "--test",
            "review_speed",
            "--test",
            "review_null",
            "--test",
            "review_rank",
            "--",
            "--nocapture",
            "--test-threads=1",
        ],
        cwd=work,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--prepare-only",
        type=Path,
        metavar="NEW_DIR",
        help="keep the export for inspection and skip execution",
    )
    args = cli.parse_args()
    if args.prepare_only:
        prepare(args.prepare_only.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="module-review-") as tmp:
            replay(Path(tmp) / "export")
