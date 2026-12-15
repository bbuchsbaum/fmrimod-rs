"""SL2 frozen simulation. Usage: inference.py NEW_OUTPUT_DIRECTORY."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.stats import t, norm
import study

K = 30000
HERE = Path(__file__).resolve().parent
BIN = Path(os.environ["SLBIN"])
study.EXE = BIN / "second_level_study"
CELLS = ["linked30", "reverse30", "gradual30", "linked100", "clean30", "estimated30"]


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def generate(cell, arm):
    key = f"SL2/evaluation/{cell}/{arm}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    n = 100 if cell == "linked100" else 30
    b = rng.standard_normal((K, n)) * np.sqrt(0.4)
    if cell == "clean30":
        v = rng.uniform(0.1, 1.1, b.shape)
    elif cell == "gradual30":
        v = 0.6 - 0.5 * np.tanh(b / np.sqrt(0.4))
    elif cell == "reverse30":
        v = np.where(b > 0, 1.1, 0.1)
    else:
        v = np.where(b > 0, 0.1, 1.1)
    truth = 0.0 if arm == "null" else 0.4
    y = truth + b + np.sqrt(v) * rng.standard_normal(b.shape)
    if cell == "estimated30":
        v *= rng.chisquare(20, b.shape) / 20
    return y.astype("<f4"), v.astype("<f4"), truth


def fit(y, v):
    n = y.shape[1]
    rows, _ = study.rust(np.ones((n, 1)), np.ones(1), y, v, ["PM-mKH", "REML-mKH"])
    buf = subprocess.check_output(
        [BIN / "participant_ols", str(n), str(K), "0"], input=y.T.tobytes()
    )
    rows["cubic"] = np.frombuffer(buf, dtype="<f8").reshape(K, 7)
    m = y.mean(1, dtype=float)
    se = y.std(1, dtype=float, ddof=1) / np.sqrt(n)
    q = m / se
    h = t.ppf(0.975, n - 1) * se
    rows["ordinary"] = np.column_stack(
        (m, se, q, 2 * t.sf(abs(q), n - 1), m - h, m + h)
    )
    return rows


def wilson(x):
    z = norm.ppf(0.975)
    p = x / K
    d = 1 + z * z / K
    h = z * np.sqrt(p * (1 - p) / K + z * z / (4 * K * K))
    return [(p + z * z / (2 * K) + sign * h) / d for sign in [-1, 1]]


def score(a, truth):
    valid = np.isfinite(a).all(axis=1)
    reject = valid & (a[:, 3] < 0.05)
    cover = valid & (a[:, 4] <= truth) & (truth <= a[:, 5])
    counts = dict(
        valid=int(valid.sum()),
        reject=int(reject.sum()),
        cover=int(cover.sum()),
        left=int((reject & (a[:, 2] < 0)).sum()),
        right=int((reject & (a[:, 2] >= 0)).sum()),
    )
    ci = wilson(counts["cover"])
    lo, hi = wilson(counts["reject"])
    ok = counts["valid"] >= 0.999 * K and ci[0] >= 0.94 and ci[1] <= 0.96
    if not truth:
        ok = ok and lo >= 0.04 and hi <= 0.06
        counts["tail_flag"] = any(
            not 0.015 <= counts[k] / K <= 0.035 for k in ("left", "right")
        )
    return (
        dict(
            **counts,
            passed=bool(ok),
            bias=float(a[valid, 0].mean() - truth),
            width=float((a[valid, 5] - a[valid, 4]).mean()),
            coverage_ci=ci,
            rejection_ci=[lo, hi],
            sha256=digest(a),
        ),
        reject,
    )


def evaluate(dest):
    dest.mkdir()
    report = {}
    for cell in CELLS:
        item = report[cell] = {}
        for arm in ["null", "signal"]:
            y, v, truth = generate(cell, arm)
            rows = fit(y, v)
            key = f"{cell}-{arm}"
            np.savez(dest / (key + ".npz"), y=y, v=v, **rows)
            np.savetxt(
                dest / (key + ".csv"),
                np.column_stack((rows["cubic"][:12], y[:12])),
                delimiter=",",
            )
            result = item[arm] = {"inputs": [digest(y), digest(v)]}
            detects = {}
            for name, a in rows.items():
                result[name], detects[name] = score(a, truth)
            print(
                key,
                [
                    (k, result[k]["valid"], result[k]["reject"], result[k]["cover"])
                    for k in rows
                ],
                flush=True,
            )
        item["paired"] = {}
        for k in rows:
            if k == "cubic" or not all(
                item[a][m]["passed"] for a in ["null", "signal"] for m in ["cubic", k]
            ):
                continue
            d = detects["cubic"].astype(float) - detects[k]
            h = norm.ppf(0.975) * d.std(ddof=1) / np.sqrt(K)
            item["paired"][k] = [d.mean(), d.mean() - h, d.mean() + h]
    subprocess.run(["Rscript", "--vanilla", HERE / "check.R", dest], check=True)
    (dest / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
