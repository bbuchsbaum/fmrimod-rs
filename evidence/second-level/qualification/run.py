"""Frozen SL1 data generation and raw native/rust fits. No scoring."""
from pathlib import Path
import json
import os
import hashlib
import sys
import subprocess
import tempfile
import time
import numpy as np
from scipy import stats, signal
import study
import native
import robust

HERE = Path(__file__).resolve().parent
BIN = Path(os.environ["SLBIN"])
ROOT = Path(os.environ["SLROOT"])
PRIMARY = ("mean30", "est30", "small8", "adj100", "diff30", "ar30", "ri30", "slope30")
REPEAT = ("ri30", "slope30", "visit_boundary", "unequal_visits")
STRESS = (
    "boundary",
    "df4",
    "unequal",
    "leverage",
    "tails",
    "extreme",
    "precision",
    "linked",
    "missing",
    "influential",
    "ar95",
    "visit_boundary",
    "unequal_visits",
)
PEERS = ("flame1", "flame12", "mema", "spm")
ARMS = ("null", "signal")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pins():
    out = {
        "peers": native.pins(),
        "executables": {
            s: digest(BIN / ("second_level_" + s))
            for s in ("ar", "visits", "study", "bench")
        },
        "streams": {},
    }
    for cell in PRIMARY + STRESS:
        n = 10000 if cell in PRIMARY else 1000
        out["streams"][cell] = {
            a: hashlib.sha256(
                b"".join(
                    study.seed("evaluation", cell, a, i).to_bytes(8, "big")
                    for i in range(n)
                )
            ).hexdigest()
            for a in ARMS
        }
    src = Path(os.environ["AR_SOURCE"])
    a = json.loads((src / "tasks.json").read_text())
    assert digest(src / "tasks.tar") == a["sha256"]
    out["archive"] = a["sha256"]
    out["participants"] = {
        k: v["sha256"]
        for k, v in a["files"].items()
        if k.startswith(("motor/sub-", "bart/sub-")) and k.endswith(".npz")
    }
    return out


def binary(exe, arg, y, cols):
    proc = subprocess.run(
        [BIN / ("second_level_" + exe), str(arg)],
        input=np.ascontiguousarray(y, dtype="<f8").tobytes(),
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f8").reshape(len(y), cols), json.loads(
        proc.stderr
    )


def ar(phase, cell, arm, k):
    rho = 0.4 if cell == "ar30" else 0.95
    theta = 0.4 if arm == "signal" else 0.0
    task = np.arange(160) // 10 % 2 - 0.5
    keep = np.delete(
        np.arange(160), [a + j for a in (18, 62, 103, 139) for j in range(3)]
    )
    x = np.column_stack([np.ones(160), task])[keep]
    cor = rho ** abs(keep[:, None] - keep)
    a = np.linalg.solve(cor, x)
    geom = np.linalg.inv(x.T @ a)
    scale = geom[1, 1]
    result = []
    errors = {}
    for start in range(0, k, 200):
        data = []
        for j in range(start, min(k, start + 200)):
            rng = np.random.default_rng(study.seed(phase, cell, arm, j))
            var = rng.uniform(0.1, 1.1, 30)
            b = rng.standard_normal(30) * np.sqrt(0.4)
            z = rng.standard_normal((30, 160))
            z[:, 1:] *= np.sqrt(1 - rho * rho)
            e = signal.lfilter([1.0], [1.0, -rho], z)
            data.append((theta + b[:, None]) * task + e * np.sqrt(var[:, None] / scale))
        data = np.concatenate(data)
        row, err = binary("ar", rho, data, 5)
        for key, val in err.items():
            errors[key] = errors.get(key, 0) + val
        # Independent dense oracle for specified GLS and variance.
        y = data[:, keep]
        beta = y @ a @ geom
        res = y - beta @ x.T
        np.testing.assert_allclose(row[:, 3], beta[:, 1], atol=2e-9, rtol=1e-9)
        np.testing.assert_allclose(
            row[:, 4],
            (res * np.linalg.solve(cor, res.T).T).sum(1) * scale / (len(keep) - 2),
            atol=2e-9,
            rtol=1e-9,
        )
        result.append(row.reshape(-1, 30, 5))
    z = np.concatenate(result)
    return z, theta, errors


def repeated(phase, cell, arm, k):
    slope = cell != "ri30"
    target = (0.2 if slope else 0.4) if arm == "signal" else 0.0
    g = np.array([[0.4, 0.1], [0.1, 0.2]]) if slope else np.diag([0.4, 0.0])
    eta = 0.1 if slope else 0.0
    if cell == "visit_boundary":
        g *= 0
        eta = 0.0
    x = np.column_stack([np.ones(3), [-1.0, 0.0, 1.0]])
    z = x[:, int(slope)]
    root = np.linalg.cholesky(x @ g @ x.T + (0.25 + eta) * np.eye(3) + 0.05)
    y = np.stack(
        [
            np.random.default_rng(study.seed(phase, cell, arm, i)).standard_normal(
                (30, 3)
            )
            @ root.T
            + target * z
            for i in range(k)
        ]
    )
    fit, err = binary("visits", cell, y, 10)
    if cell != "unequal_visits":
        effects = y @ z / (z @ z)
        ok = np.isfinite(fit[:, 0])
        mu = effects.mean(1)
        se = effects.std(1, ddof=1) / np.sqrt(30)
        np.testing.assert_allclose(
            fit[ok, 7:],
            np.stack([mu, se, 2 * stats.t.sf(abs(mu / se), 29)], axis=1)[ok],
            atol=2e-10,
            rtol=2e-10,
        )
    return dict(
        visits=fit,
        truth=target,
        failures=json.dumps(err),
        sample=y[:10],
        input_hash=hashlib.sha256(y.tobytes()).hexdigest(),
    )


def ols(x, c, y):
    a = np.linalg.pinv(x)
    df = len(x) - len(c)
    b = y @ a.T
    var = ((y - b @ x.T) ** 2).sum(1) / df
    s = np.sqrt(var * ((c @ a) ** 2).sum())
    est = b @ c
    h = stats.t.ppf(0.975, df) * s
    return np.column_stack(
        [est, s, est / s, 2 * stats.t.sf(abs(est / s), df), est - h, est + h]
    )


def independent(phase, cell, arm, k):
    extra = {}
    if cell in ("ar30", "ar95"):
        z, theta, err = ar(phase, cell, arm, k)
        extra["ar"] = z
        extra["ar_failures"] = json.dumps(err)
        x, c, _ = study.design("mean30", 30)
        y, v = z[:, :, 0], z[:, :, 1]
        extra["specified"] = study.rust(
            x, c, z[:, :, 3].astype("f4"), z[:, :, 4].astype("f4"), ("REML-mKH",)
        )[0]["REML-mKH"]
    elif cell in robust.STRESS:
        x, c, y, v, theta = robust.generate(phase, cell, arm, k)
    else:
        x, c, y, v, theta = study.draw(phase, cell, arm, study.CELLS[cell], k)
    y, v = [a.astype("f4").astype(float) for a in (y, v)]
    valid = (np.isfinite(y) & np.isfinite(v) & (v > 0)).all(1)
    fits, receipt = study.rust(x, c, y, v, ("PM-mKH", "REML-mKH", "FE-z", "DL-z"))
    return dict(
        x=x,
        c=c,
        y=y,
        v=v,
        truth=theta,
        valid=valid,
        OLS=ols(x, c, y),
        receipt=json.dumps(receipt),
        **fits,
        **extra,
    )


def inputs(dest, phase, cell, arm, k):
    file = dest / f"{cell}-{arm}.npz"
    if file.exists():
        return
    fn = repeated if cell in REPEAT else independent
    out = fn(phase, cell, arm, k)
    tmp = file.with_suffix(".part.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(file)
    print("generated", file.name, flush=True)


def peers(dest, cell, arm):
    stem = f"{cell}-{arm}"
    data = np.load(dest / (stem + ".npz"))
    x, c, valid = data["x"], data["c"], data["valid"]
    ids = [f"sub{i:03d}" for i in range(len(x))]
    design = {1: "mean", 2: "diff", 3: "adj"}[len(c)]
    k = int(valid.sum())
    mask = np.ones({10000: (20, 20, 25), 500: (10, 10, 5)}.get(k, (1, 1, k)), bool)
    pending = [p for p in PEERS if not (dest / f"{stem}-{p}.npy").exists()]
    if not pending:
        return
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "data"
        native.prepare(
            d, ids, x, c, data["y"][valid].T, data["v"][valid].T, mask, design_ids=ids
        )
        for name in pending:
            t = time.monotonic()
            if name == "spm":
                res = native.spm(d, mask)
            elif name == "mema":
                res = native.mema(d, mask, design, ids, x)
            else:
                res = native.flame(d, mask, name)
            z = np.full((len(valid), 3), np.nan)
            z[valid] = np.column_stack(res)
            log = (d / f"{name}.log").read_text()
            if name == "mema" and "Error in " in log:
                raise ValueError(log[-1000:])
            rec = dict(
                seconds=time.monotonic() - t,
                args=json.loads((d / f"{name}.args.json").read_text()),
                inputs={
                    f.name: digest(f) for f in d.glob("*.nii") if f.name != "mema.nii"
                },
                log_hash=digest(d / f"{name}.log"),
            )
            (dest / f"{stem}-{name}.json").write_text(json.dumps(rec, indent=2) + "\n")
            path = dest / f"{stem}-{name}.npy"
            np.save(path.with_suffix(".part.npy"), z)
            path.with_suffix(".part.npy").rename(path)
            print(stem, name, round(rec["seconds"], 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pin":
        (HERE / "pins.json").write_text(
            json.dumps(pins(), sort_keys=True, indent=2) + "\n"
        )
    elif sys.argv[1] == "smoke":
        for cell in (
            "ar30",
            "ar95",
            "ri30",
            "slope30",
            "visit_boundary",
            "unequal_visits",
        ):
            (repeated if cell in REPEAT else independent)("dev", cell, "signal", 12)
            print("OK", cell, flush=True)
    else:
        assert sys.argv[1] == "evaluation"
        assert pins() == json.loads((HERE / "pins.json").read_text())
        dest = ROOT / "evaluation"
        dest.mkdir(exist_ok=True)
        which = sys.argv[2]
        for cell in PRIMARY + STRESS:
            for arm in ARMS:
                if which == "generate":
                    inputs(
                        dest,
                        "evaluation",
                        cell,
                        arm,
                        10000 if cell in PRIMARY else 1000,
                    )
                elif (
                    which == "peers"
                    and cell in PRIMARY
                    and cell not in REPEAT
                    and (not sys.argv[3:] or cell in sys.argv[3:])
                ):
                    peers(dest, cell, arm)
