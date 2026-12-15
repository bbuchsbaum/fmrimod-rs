"""SL1 whole-image transfer and cost harness. Run in a dedicated scratch directory."""
from pathlib import Path
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import numpy as np
import nibabel as nib
import psutil
import native
import study
from run import ROOT, BIN, HERE, digest

EXE = BIN / "second_level_images"
RESULT = ROOT / "cost"
PIN = json.loads((HERE / "pins.json").read_text())
SYN = ("mean30", "adj30", "mean100", "adj100")
PUBLIC = ("bart", "motor")
ARMS = ("observed", "null", "signal")


def public(cell):
    size = 16 if cell == "bart" else 10
    ids = [f"sub-{i:02d}" for i in range(2, size + 1)]
    mask = None
    archive = Path(os.environ["AR_SOURCE"]) / "tasks.tar"
    assert digest(archive) == PIN["archive"]
    data = []
    with tarfile.open(archive) as f:
        for s in ids:
            key = f"{cell}/{s}.npz"
            payload = f.extractfile(key).read()
            assert hashlib.sha256(payload).hexdigest() == PIN["participants"][key]
            a = np.load(io.BytesIO(payload))
            x, y, m = a["x0"], a["y0"], a["mask"]
            assert np.linalg.matrix_rank(x) == x.shape[1] and m.sum() == y.shape[1]
            mask = m.copy() if mask is None else mask & m
            pinv = np.linalg.pinv(x.astype(float))
            b = pinv @ y
            var = ((y - x @ b) ** 2).sum(0) / (len(x) - len(b)) * (pinv[1] @ pinv[1])
            data.append((m, b[1], var))
    y, v = [np.stack([a[j][mask[a[0]]] for a in data]) for j in [1, 2]]
    shape = (7, 1523, 1) if cell == "bart" else (19, 23, 15)
    assert y.shape[1] == np.prod(shape)
    return ids, y, v, shape, hashlib.sha256(mask.tobytes()).hexdigest()


def make(cell, arm, folder, cache):
    if cell in SYN or cell == "smoke":
        n = 100 if cell.endswith("100") else 30
        shape = (10, 10, 5) if cell == "smoke" else (50, 80 if n == 100 else 40, 50)
        ids = [f"sub{i:03d}" for i in range(n)]
        args = [EXE, "generate", str(n), str(np.prod(shape))]
        y, v = np.frombuffer(subprocess.check_output(args), dtype="<f4").reshape(
            2, n, -1
        )
        mhash = None
    else:
        if cell not in cache:
            cache[cell] = public(cell)
        ids, y, v, shape, mhash = cache[cell]
        n = len(ids)
        if arm != "observed":
            rng = np.random.default_rng(study.seed("evaluation", cell, arm, 0))
            shift = 0.4 * np.sqrt(np.mean(y * y, axis=0)) if arm == "signal" else 0.0
            y = y * rng.choice([-1.0, 1.0], (n, 1)) + shift
    x, c, _ = study.design(cell, n)
    mask = np.ones(shape, bool)
    native.prepare(folder, ids, x, c, y, v, mask, design_ids=ids)
    meta = dict(
        cell=cell,
        arm=arm,
        ids=ids,
        shape=list(shape),
        source_mask=mhash,
        inputs={p.name: digest(p) for p in folder.iterdir()},
        input_bytes=sum(p.stat().st_size for p in folder.iterdir()),
    )
    (folder / "meta.json").write_text(json.dumps(meta) + "\n")
    return meta


def child(folder, method, budget):
    info = json.loads((folder / "meta.json").read_text())
    ids = info["ids"]
    n = len(ids)
    start = time.monotonic()
    mask = nib.load(folder / "mask.nii").get_fdata().astype(bool)
    x = np.loadtxt(folder / "x.txt", ndmin=2)
    assert (folder / "ids.txt").read_text().splitlines() == ids
    assert mask.all() and mask.shape == tuple(info["shape"])
    detail = {}
    if method == "rust":
        # Stream one float32 assay at a time in participant-major order.
        estimator = "REML" if info["cell"] in PUBLIC else "PM"
        args = [
            str(EXE),
            estimator,
            str(n),
            str(mask.size),
            str(budget),
            str(x.shape[1]),
        ]
        with (folder / "raw.bin").open("wb") as out:
            with subprocess.Popen(
                args,
                cwd=folder,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.PIPE,
            ) as proc:
                for key in ("cope", "varcope"):
                    a = np.asarray(nib.load(folder / (key + ".nii")).dataobj)
                    assert a.shape == (*mask.shape, n)
                    proc.stdin.write(
                        np.ascontiguousarray(a.transpose(3, 0, 1, 2), dtype="<f4").data
                    )
                    del a
                proc.stdin.close()
                text = proc.stderr.read().decode()
                assert proc.wait() == 0, text
        detail = json.loads(text)
        detail["args"] = [EXE.name, *args[1:]]
        arrays = np.fromfile(folder / "raw.bin", dtype="<f4").reshape(-1, 3).T
    elif method == "mema":
        arrays = native.mema(
            folder, mask, "mean" if x.shape[1] == 1 else "adj", ids, x, jobs=budget
        )
        assert "Error in " not in (folder / "mema.log").read_text()
    elif method == "spm":
        arrays = native.spm(folder, mask)
    else:
        arrays = native.flame(folder, mask, method)
    if method != "rust":
        detail["args"] = json.loads((folder / (method + ".args.json")).read_text())
    if not all(np.isfinite(a).all() and a.size == mask.size for a in arrays):
        raise ValueError("invalid return")
    if np.min(arrays[2]) < 0 or np.max(arrays[2]) > 1:
        raise ValueError("invalid p")
    for key, values in zip(("effect", "statistic", "p"), arrays, strict=True):
        native.image(folder, key, np.asarray(values, dtype="<f4").reshape(mask.shape))
        with (folder / (key + ".nii")).open("rb") as f:
            os.fsync(f.fileno())
    seconds = time.monotonic() - start
    detail.update(seconds=seconds, workers=budget if method in ("rust", "mema") else 1)
    print(json.dumps(detail))


def monitor(args, folder, log, limit=43200):
    # Sampling covers the adapter, worker binary and descendants. Record
    # aggregate RSS including shared mappings. This is not private memory.
    rss = threads = processes = 0
    seen = {}
    workers = {}
    scan = 0.0
    began = time.monotonic()
    with log.open("w") as stream:
        p = subprocess.Popen(
            args,
            stdout=stream,
            stderr=subprocess.STDOUT,
            cwd=folder,
            start_new_session=True,
        )
        parent = psutil.Process(p.pid)
        while p.poll() is None:
            r = t = 0
            try:
                tree = [parent, *parent.children(recursive=True)]
                # R snow workers are reparented after R launches them in
                # the background. Include only R processes in this child's
                # dedicated session and unique working directory.
                if "mema" in args and args[-1] == "8" and time.monotonic() > scan:
                    scan = time.monotonic() + 0.15
                    for candidate in psutil.process_iter(["name"]):
                        if candidate.info["name"] != "R":
                            continue
                        try:
                            if (
                                os.getsid(candidate.pid) == p.pid
                                and Path(candidate.cwd()).resolve() == folder.resolve()
                                and any("RSOCKnode" in a for a in candidate.cmdline())
                            ):
                                workers[candidate.pid] = candidate
                        except (psutil.Error, ProcessLookupError):
                            pass
                tree = list(
                    {
                        q.pid: q for q in [*tree, *workers.values()] if q.is_running()
                    }.values()
                )
                for proc in tree:
                    try:
                        with proc.oneshot():
                            r += proc.memory_info().rss
                            t += proc.num_threads()
                            seen[proc.pid] = proc.name()
                    except psutil.NoSuchProcess:
                        pass
                rss = max(rss, r)
                threads = max(threads, t)
                processes = max(processes, len(tree))
                if r > 16 * 2**30 or time.monotonic() - began > limit:
                    for proc in reversed(tree):
                        try:
                            proc.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    raise RuntimeError("SL1 resource ceiling")
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.025)
        if p.returncode:
            raise RuntimeError(log.read_text()[-2400:])
    return dict(
        wall=time.monotonic() - began,
        rss=rss,
        threads=threads,
        processes=processes,
        snow=len(workers),
        programs=sorted(set(seen.values())),
    )


def memory(dest):
    for n, k in [(30, 100000), (100, 200000)]:
        for jobs in (1, 8):
            path = dest / f"prepared-{n}-{jobs}.json"
            if path.exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                log = d / "fits.jsonl"
                args = [BIN / "second_level_bench", str(n), str(k), str(jobs), "1"]
                info = monitor(args, d, log)
                rows = [json.loads(s) for s in log.read_text().splitlines()]
                assert len(rows) == 12 and all(r["failed"] == 0 for r in rows)
                info.update(fits=rows)
                path.write_text(json.dumps(info) + "\n")
                print(path.name, flush=True)


def trial(dest, source, meta, method, budget, i, track):
    name = f"{meta['cell']}-{meta['arm']}-{track}-{budget}-{i}-{method}"
    receipt = dest / (name + ".json")
    if receipt.exists():
        return
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        d = Path(tmp)
        for p in source.iterdir():
            os.link(p, d / p.name)
        log = d / "child.log"
        args = [
            sys.executable,
            Path(__file__).resolve(),
            "child",
            d,
            method,
            str(budget),
        ]
        t = monitor(args, d, log)
        t.update(json.loads(log.read_text().splitlines()[-1]))
        t.update(
            cell=meta["cell"],
            arm=meta["arm"],
            method=method,
            budget=budget,
            trial=i,
            track=track,
        )
        t["scratch"] = (
            sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
            - meta["input_bytes"]
        )
        assert t["scratch"] < 100 * 2**30
        maps = np.stack(
            [
                np.asarray(nib.load(d / (s + ".nii")).dataobj).ravel()
                for s in ("effect", "statistic", "p")
            ]
        )
        t["output"] = hashlib.sha256(maps.tobytes()).hexdigest()
        if i == 0:
            np.save(dest / (name + ".npy"), maps)
        receipt.write_text(json.dumps(t) + "\n")
        print(name, round(t["seconds"], 3), t["rss"], flush=True)


def main(mode):
    assert (
        native.pins() == PIN["peers"]
        and digest(BIN / "second_level_bench") == PIN["executables"]["bench"]
    )
    dest = RESULT if mode != "smoke" else ROOT / "smoke2"
    dest.mkdir(exist_ok=True)
    host = dict(
        platform=platform.platform(),
        cpu=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        psutil=psutil.__version__,
        exe=digest(EXE),
        script=digest(Path(__file__)),
    )
    if (dest / "host.json").exists():
        prior = json.loads((dest / "host.json").read_text())
        if (
            prior["script"]
            == "f4b9fa5c1218792ee12d10373f02456fa53cf1039107ab99fceb082a9834f37a"
        ):
            # Original primary run stored tuples, reloaded as JSON arrays.
            # Preserve the initial receipt and pin this resume separately.
            prior["script"] = host["script"]
        assert prior == host
    else:
        (dest / "host.json").write_text(json.dumps(host) + "\n")
    stamp = dest / f"host-{mode}.json"
    if stamp.exists():
        assert json.loads(stamp.read_text()) == host
    stamp.write_text(json.dumps(host) + "\n")
    if mode == "memory":
        memory(dest)
        return
    cache = {}
    cells = {"primary": SYN, "refine": SYN, "public": PUBLIC, "smoke": ("smoke",)}[mode]
    for cell in cells:
        for arm in ARMS if cell in PUBLIC else ("observed",):
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "source"
                meta = make(cell, arm, src, cache)
                file = dest / f"inputs-{cell}-{arm}.json"
                if file.exists():
                    assert meta == json.loads(file.read_text())
                file.write_text(json.dumps(meta) + "\n")
                budgets = (1,) if mode == "refine" or arm != "observed" else (1, 8)
                for budget in budgets:
                    methods = ["rust", "mema"]
                    if mode == "refine":
                        methods = ["flame12", "rust"]
                    elif budget == 1:
                        methods += ["flame1", "spm"]
                        if cell in PUBLIC or mode == "smoke":
                            methods.append("flame12")
                    for i in range(1 if mode == "smoke" or arm != "observed" else 6):
                        offset = i % len(methods)
                        for name in methods[offset:] + methods[:offset]:
                            trial(dest, src, meta, name, budget, i, mode)


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        main(sys.argv[1])
