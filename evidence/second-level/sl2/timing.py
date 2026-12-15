"""SL2. Use SL1's image benchmark environment, plus SLBASE."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import bench
import numpy as np
import nibabel as nib

BASE = Path(os.environ["SLBASE"]) / "second_level_images"
OLS = bench.BIN / "participant_ols"
MAPS = ("effect", "statistic", "p")
METHODS = ["baseline", "rust", "ols", "spm"]


def child(folder, method):
    if method != "ols":
        if method == "baseline":
            bench.EXE = BASE
            method = "rust"
        return bench.child(folder, method, 1)
    meta = json.loads((folder / "meta.json").read_text())
    start = time.monotonic()
    mask = nib.load(folder / "mask.nii").get_fdata().astype(bool)
    assert mask.all() and list(mask.shape) == meta["shape"]
    x = np.loadtxt(folder / "x.txt")
    assert (folder / "ids.txt").read_text().splitlines() == meta["ids"]
    n = len(x)
    args = [str(OLS), str(n), str(mask.size), str(x.shape[1])]
    with (folder / "raw.bin").open("wb") as out:
        with subprocess.Popen(args, cwd=folder, stdin=subprocess.PIPE, stdout=out) as p:
            a = np.asarray(nib.load(folder / "cope.nii").dataobj)
            assert a.shape == (*mask.shape, n)
            p.stdin.write(
                np.ascontiguousarray(a.transpose(3, 0, 1, 2), dtype="<f4").data
            )
            del a
            p.stdin.close()
            assert p.wait() == 0
    arrays = np.fromfile(folder / "raw.bin", dtype="<f4").reshape(mask.size, 3).T
    assert np.isfinite(arrays).all()
    for key, values in zip(MAPS, arrays, strict=True):
        bench.native.image(folder, key, values.reshape(mask.shape))
        with (folder / (key + ".nii")).open("rb") as f:
            os.fsync(f.fileno())
    print(
        json.dumps(
            dict(
                seconds=time.monotonic() - start, workers=1, args=[OLS.name, *args[1:]]
            )
        )
    )


def main(root):
    assert bench.native.pins() == bench.PIN["peers"]
    source = root / "source"
    meta = bench.make("adj100", "observed", source, {})
    result = dict(
        inputs=meta["inputs"],
        pins=bench.native.pins(),
        binaries={k: bench.digest(p) for k, p in zip(METHODS, [BASE, bench.EXE, OLS])},
        runs=[],
    )
    first = {}
    for i in range(9):
        rows = {}
        j = i % 4
        for method in METHODS[j:] + METHODS[:j]:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp)
                for p in source.iterdir():
                    os.link(p, folder / p.name)
                log = folder / "child.log"
                t = bench.monitor(
                    [sys.executable, Path(__file__).resolve(), folder, method],
                    folder,
                    log,
                )
                t.update(json.loads(log.read_text().splitlines()[-1]))
                maps = np.stack(
                    [np.asarray(nib.load(folder / (s + ".nii")).dataobj) for s in MAPS]
                )
                assert maps.shape == (3, *meta["shape"]) and np.isfinite(maps).all()
                t["output"] = hashlib.sha256(maps.tobytes()).hexdigest()
                if not i:
                    first[method] = maps
                np.testing.assert_array_equal(maps, first[method])
                rows[method] = t
                print(i, method, round(t["seconds"], 3), flush=True)
        assert rows["baseline"]["evaluations"] == rows["rust"]["evaluations"]
        np.testing.assert_array_equal(first["baseline"], first["rust"])
        np.testing.assert_allclose(first["ols"], first["spm"], rtol=2e-6, atol=2e-6)
        result["runs"].append(rows)
    result["ols_max_abs"] = (
        np.abs(first["ols"] - first["spm"]).reshape(3, -1).max(1).tolist()
    )
    for key in ["seconds", "wall", "rss"]:
        z = {k: np.array([r[k][key] for r in result["runs"][1:]]) for k in METHODS}
        result[key] = {k: float(np.median(v)) for k, v in z.items()}
        if key != "rss":
            result[key]["paired"] = {
                a + "/" + b: float(np.median(z[a] / z[b]))
                for a, b in [("baseline", "rust"), ("spm", "rust"), ("spm", "ols")]
            }
        print(key, result[key])
    Path(__file__).with_name("timings.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(Path(sys.argv[1]), sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            main(Path(tmp))
