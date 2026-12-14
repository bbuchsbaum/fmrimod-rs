"""Apply the locked compact support to every peer without singleton axes."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import bench
from bench import RESULT, ROOT, PUBLIC, ARMS, study, native, digest, EXE, PIN

SHAPES = {"bart": [(13, 19, 21), (14, 17, 23)], "motor": [(19, 23, 15)]}


def prepare(folder, cell, arm):
    base = folder / "original"
    info = bench.make(cell, arm, base, {})
    ids = info["ids"]
    x, c, _ = study.design(cell, len(ids))
    mask = np.ones(info["shape"], bool)
    y, v = [native.read(base, key + ".nii", mask).T for key in ("cope", "varcope")]
    start = 0
    pieces = []
    for j, shape in enumerate(SHAPES[cell]):
        d = folder / f"part{j}"
        end = start + int(np.prod(shape))
        native.prepare(
            d,
            ids,
            x,
            c,
            y[:, start:end],
            v[:, start:end],
            np.ones(shape, bool),
            design_ids=ids,
        )
        meta = dict(
            info,
            shape=shape,
            inputs={p.name: digest(p) for p in d.iterdir()},
            input_bytes=sum(p.stat().st_size for p in d.iterdir()),
            offset=start,
        )
        for name, a in (("cope", y), ("varcope", v)):
            np.testing.assert_array_equal(
                native.read(d, name + ".nii", np.ones(shape, bool)).T, a[:, start:end]
            )
        (d / "meta.json").write_text(json.dumps(meta) + "\n")
        pieces.append((d, meta))
        start = end
    assert start == mask.size
    return pieces


def main():
    assert native.pins() == PIN["peers"]
    assert json.loads((RESULT / "host.json").read_text())["exe"] == digest(EXE)
    dest = ROOT / "public"
    dest.mkdir(exist_ok=True)
    for cell in PUBLIC:
        for arm in ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                pieces = prepare(Path(tmp), cell, arm)
                meta = dest / f"inputs-{cell}-{arm}.json"
                record = json.dumps([m for _, m in pieces]) + "\n"
                if meta.exists():
                    assert meta.read_text() == record
                meta.write_text(record)
                for jobs in (1, 8) if arm == "observed" else (1,):
                    methods = ["rust", "mema"]
                    if jobs == 1:
                        methods.extend(["flame1", "spm", "flame12"])
                    for i in range(6 if arm == "observed" else 1):
                        first = i % len(methods)
                        for name in methods[first:] + methods[:first]:
                            for j, (d, info) in enumerate(pieces):
                                bench.trial(dest, d, info, name, jobs, i, f"part{j}")


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        for cell in PUBLIC:
            with tempfile.TemporaryDirectory() as tmp:
                parts = prepare(Path(tmp), cell, "observed")
                print(cell, [m["shape"] for _, m in parts])
    else:
        main()
