"""Send the original held-out estimates to a separate R scoring implementation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

Q = Path(__file__).resolve().parent
LOCKS = Q / "results"
DESIGNS = ("block40", "block28")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def send(output, data, shape):
    assert data.shape == shape
    output.write(np.ascontiguousarray(data, dtype="<f8").tobytes())


def raw(root, results, key):
    locks = [
        digest(LOCKS / name) for name in ("native-inputs.json", "candidate.json", "supplement.json")
    ]
    with np.load(root / "prior" / f"frozen-{key}.npz") as old:
        assert old["lock"].item() == locks[1]
        assert old["methods"].tolist() == [
            "directional-base",
            "directional",
            "envelope",
            "fixed",
            "population",
        ]
        earlier = old["intervals"][2000:]
        ids = old["inputs"][2000:]
    assert len(set(ids)) == 5000
    with tempfile.TemporaryDirectory(dir=root) as d:
        receipt = Path(d) / "r-check.json"
        command = ["Rscript", str(Q / "recheck.R"), key, str(results), str(receipt)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as p:
            with p.stdin as stream:
                for i in range(0, 5000, 25):
                    name = f"qualification-{key}-{i:04}.npz"
                    blocks = []
                    for group, pin, n in zip(
                        ("provider-maps", "rust-maps", "supplement"), locks, (4, 10, 3)
                    ):
                        with np.load(root / group / name) as z:
                            assert z["lock"].item() == pin
                            np.testing.assert_array_equal(z["inputs"], ids[i : i + 25])
                            block = z["raw"]
                            assert block.shape == (25, n, 54, 27)
                            blocks.append(block)
                            if group == "rust-maps":
                                known, shift, unit = z["known"], z["shift"], z["sd"]
                    send(stream, np.concatenate(blocks, axis=1), (25, 17, 54, 27))
                    send(stream, known, (25, 54, 3))
                    send(stream, shift, (25, 54))
                    send(stream, unit, (25, 54))
                    send(stream, earlier[i : i + 25], (25, 5, 54, 2))
            if p.wait():
                raise RuntimeError(f"Independent R check failed for {key}")
        result = read(receipt)
    result.update(locks=locks, script=digest(Path(__file__)), r=digest(Q / "recheck.R"))
    (results / f"{key}-r.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--design", choices=DESIGNS)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    for task in (args.design,) if args.design else DESIGNS:
        raw(args.root, args.results, task)
