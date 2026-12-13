"""Verify the byte-level numerical replay of both Rust evidence runners.

The executable hashes remain part of the study lock. This check neither
edits that lock nor assumes a different build is a valid replacement.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from earlier import runner, SEED
from native import ROOT, digest
from rust import BINARY, REPO, RUST, stream
from rust_batch import check_lock
from simulation import TASKS, draw

PINS = ROOT / "results"
WITNESS = PINS / "replay.json"


def fingerprint(a):
    assert np.isfinite(a).all()
    return {"shape": list(a.shape), "sha256": sha256(a.astype("<f8").tobytes()).hexdigest()}


def playback(folder):
    for name in TASKS:
        case = draw(name, "verification", 43)
        n, p = case.x.shape
        raw, _, _ = stream(
            case.x, case.tr, case.mask, case.spacing, [(case.ids, case.y)],
            1, len(case.ids), n - 1, binary=folder / "ar_comparison",
        )
        assert raw.shape == (1, len(RUST), len(case.ids), 3 + n - 1)
        record = {"input": case.fingerprint(), "estimators": fingerprint(raw)}
        if name in ("block40", "block28"):
            z = np.random.default_rng([SEED, list(TASKS).index(name), 0]).standard_normal((n, 2048))
            fit, receipt = runner.run(
                case.x, np.eye(p)[-1], {"lengths": [n], "rows": list(range(n))},
                z, case.y[:, case.ids], workers=1, block=256, binary=folder / "ordinary",
            )
            record["earlier"] = fingerprint(fit)
            record["calibration"] = fingerprint(np.array([
                [a, b, scale, *critical, *rates, ratio]
                for a, b, scale, critical, rates, ratio in receipt["calibration"]
            ]))
        yield name, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=BINARY.parent)
    parser.add_argument("--record", action="store_true", help="One-time run on the locked binaries.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    if args.record:
        assert args.bin == BINARY.parent
        result = {"lock": check_lock(), "script": digest(__file__),
                  "cases": dict(playback(args.bin))}
        with WITNESS.open("x") as f:
            f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    replay = json.loads(WITNESS.read_text())
    pinned = json.loads((PINS / "candidate.json").read_text())
    assert replay["lock"] == digest(PINS / "candidate.json")
    assert replay["script"] == digest(__file__)
    # Check the original source manifest independently of local executables.
    for k, value in pinned["source"].items():
        assert digest(REPO / k) == value, k
    binaries = {name: digest(args.bin / name) for name in pinned["binaries"]}
    assert set(replay["cases"]) == set(TASKS)
    for name, record in playback(args.bin):
        assert replay["cases"][name] == record, name
        print(name, "matches individually hashed arrays", flush=True)
    print(json.dumps({"binary_identity": binaries == pinned["binaries"],
                      "binaries": binaries, "verification_outputs_identical": True}))


if __name__ == "__main__":
    main()
