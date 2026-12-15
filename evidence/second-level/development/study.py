"""SL1 development only. Evaluation has no entry point in this program."""
from pathlib import Path
import hashlib
import json
import sys
import subprocess
from tempfile import TemporaryDirectory
import time
import numpy as np
from scipy.stats import t, chi2

EXE = Path("target/release/examples/second_level_study").resolve()
METHODS = ("PM-z", "PM-mKH", "REML-z", "REML-mKH")
CELLS = {
    "mean30": 30,
    "est30": 30,
    "small8": 8,
    "adj100": 100,
    "diff30": 30,
    "df4": 8,
    "boundary": 8,
    "leverage": 15,
    "unbalanced": 15,
    "adj30": 30,
}


def seed(phase, cell, arm, i):
    key = f"SL1/{phase}/{cell}/{arm}/{i}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def design(cell, n):
    i = np.arange(n)
    if cell in ("diff30", "unbalanced", "unequal"):
        first = {"diff30": 15, "unbalanced": 5, "unequal": 10}[cell]
        return (
            np.column_stack((i < first, i >= first)).astype(float),
            np.array([-1.0, 1.0]),
            0.6,
        )
    if cell in ("adj100", "adj30", "leverage"):
        trend = (i - (n - 1) / 2) / (n / 2)
        if cell == "leverage":
            trend[-1] = 8.0
        return (
            np.column_stack((np.ones(n), trend, i % 2 - 0.5)),
            np.array([1.0, 0.0, 0.0]),
            0.4,
        )
    return np.ones((n, 1)), np.ones(1), 0.4


def draw(phase, cell, arm, n, reps):
    x, c, signal = design(cell, n)
    target = 0.0 if arm == "null" else signal
    beta = c * target / (c @ c)
    if len(c) == 3:
        beta[1:] = [0.3, -0.2]
    mean = x @ beta
    y = np.empty((reps, n))
    v = np.empty_like(y)
    for j in range(reps):
        rng = np.random.default_rng(seed(phase, cell, arm, j))
        vi = rng.uniform(0.1, 1.1, n)
        b = rng.standard_normal(n) * np.sqrt(0.0 if cell == "boundary" else 0.4)
        y[j] = mean + b + np.sqrt(vi) * rng.standard_normal(n)
        df = {"est30": 20, "adj100": 20, "df4": 4}.get(cell)
        v[j] = vi if df is None else vi * rng.chisquare(df, n) / df
    return x, c, y.astype("f4").astype(float), v.astype("f4").astype(float), target


def rust(x, c, y, v, methods=METHODS):
    with TemporaryDirectory() as out:
        path = Path(out)
        (path / "layout.json").write_text(
            json.dumps({"contrast": c.tolist(), "n": len(x), "features": len(y)})
        )
        for name, data in [("x", x), ("y", y.T), ("v", v.T)]:
            np.asarray(data, dtype="<f8").tofile(path / (name + ".bin"))
        p = subprocess.run(
            [EXE, *methods], cwd=out, check=True, capture_output=True, text=True
        )
        receipt = {r.pop("method"): r for r in map(json.loads, p.stdout.splitlines())}
        rows = {
            name: np.fromfile(path / (name + ".bin"), dtype="<f8").reshape(len(y), 9)
            for name in methods
        }
    return rows, receipt


def gls(x, c, y, v, tau):
    w = 1 / (v + tau[:, None])
    wx = w[:, :, None] * x
    cov = np.linalg.inv(x.T @ wx)
    influence = wx @ cov
    coef = (influence.transpose(0, 2, 1) @ y[:, :, None])[:, :, 0]
    r = y - coef @ x.T
    return coef @ c, np.sqrt((cov @ c) @ c), (w * r * r).sum(1), w, influence


def satterthwaite(x, c, y, v, reference):
    b, se, _, w, influence = gls(x, c, y, v, reference[:, 6])
    np.testing.assert_allclose(
        reference[:, :2], np.column_stack((b, se)), rtol=2e-8, atol=2e-9
    )
    # tr(P^2) without a draws x subjects x subjects projector.
    a = influence.transpose(0, 2, 1) @ (w[:, :, None] * x)
    trace2 = (
        (w * w).sum(1)
        - 2 * (w * (influence * x).sum(2) * w).sum(1)
        + np.einsum("bij,bji->b", a, a)
    )
    derivative = ((influence @ c) ** 2).sum(1)
    df = se**4 * trace2 / derivative**2
    if not np.all((df > 0) & np.isfinite(df)):
        raise ValueError("invalid Satterthwaite df")
    h = t.ppf(0.975, df) * se
    return np.column_stack(
        (b, se, b / se, 2 * t.sf(abs(b / se), df), b - h, b + h, reference[:, 6], df)
    )


def profile_ml(x, c, y, v):
    # Development sensitivity method only. Maximize full likelihood over
    # beta at fixed tau². For each tau² the accepted means form an interval.
    # Project the union of these intervals to get the profile limits.
    k = len(y)
    threshold = chi2.ppf(0.95, 1)

    def point(tau):
        b, se, q, *_ = gls(x, c, y, v, tau)
        return np.log(v + tau[:, None]).sum(1) + q, b, se

    grid = np.r_[0.0, np.geomspace(1e-5, 64, 55)]
    values = [point(np.full(k, s)) for s in grid]

    def minimum(fun, extra=None):
        costs = np.stack([fun(*a) for a in values])
        idx = costs.argmin(0)
        if (idx == len(grid) - 1).any():
            raise ValueError("profile upper cap")
        lo = grid[np.maximum(0, idx - 1)]
        hi = grid[idx + 1]
        mid = grid[idx]
        if extra is not None:
            use = fun(*point(extra)) < np.min(costs, axis=0)
            loc = np.searchsorted(grid, extra)
            lo = np.where(use, grid[np.maximum(loc - 1, 0)], lo)
            hi = np.where(use, grid[np.minimum(loc + 1, len(grid) - 1)], hi)
            mid = np.where(use, extra, mid)
        for _ in range(27):
            left_mid = (lo + mid) / 2
            r = (hi + mid) / 2
            a, b, d = (fun(*point(z)) for z in (left_mid, mid, r))
            left = (a < b) & (a <= d)
            right = (d < b) & (d < a)
            lo, mid, hi = (
                np.where(left, lo, np.where(right, mid, left_mid)),
                np.where(left, left_mid, np.where(right, r, mid)),
                np.where(right, hi, np.where(left, mid, r)),
            )
        return mid

    tau = minimum(lambda f, b, s: f)
    f0, b0, s0 = point(tau)
    null = minimum(lambda f, b, s: f + (b / s) ** 2)
    f, b, s = point(null)
    lr = np.maximum(f + (b / s) ** 2 - f0, 0.0)

    def edge(sign):
        def obj(f, b, s):
            slack = threshold + f0 - f
            return np.where(
                slack >= 0, sign * b - np.sqrt(np.maximum(0.0, slack)) * s, np.inf
            )

        return sign * obj(*point(minimum(obj, tau)))

    return np.column_stack(
        (b0, s0, np.sign(b0) * np.sqrt(lr), chi2.sf(lr, 1), edge(1), edge(-1), tau)
    )


def summary(a, target):
    valid = (
        np.isfinite(a).all(1)
        & (a[:, 1] > 0)
        & (a[:, 3] >= 0)
        & (a[:, 3] <= 1)
        & (a[:, 4] <= a[:, 5])
    )
    good = a[valid]
    return dict(
        attempts=len(a),
        delivered=len(good),
        reject=int((good[:, 3] <= 0.05).sum()),
        cover=int(((good[:, 4] <= target) & (target <= good[:, 5])).sum()),
        width=float((good[:, 5] - good[:, 4]).mean()),
        bias=float((good[:, 0] - target).mean()),
        boundary=int((good[:, 6] == 0).sum()),
    )


def study(phase, folder):
    reps = {"dev": 500, "calibration": 2000}[phase]
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    audit = []
    for cell, n in CELLS.items():
        for arm in ("null", "signal"):
            x, c, y, v, target = draw(phase, cell, arm, n, reps)
            rows, receipts = rust(x, c, y, v)
            for name, fn in [
                ("Satt", lambda: satterthwaite(x, c, y, v, rows["REML-z"])),
                ("ML-profile", lambda: profile_ml(x, c, y, v)),
            ]:
                if phase == "calibration" and name == "ML-profile":
                    continue
                start = time.perf_counter()
                rows[name] = fn()
                receipts[name] = dict(seconds=time.perf_counter() - start)
            for name, a in rows.items():
                records.append(
                    dict(
                        cell=cell,
                        n=n,
                        arm=arm,
                        method=name,
                        target=target,
                        **summary(a, target),
                        **receipts[name],
                    )
                )
            if phase == "dev":
                audit.append(
                    dict(
                        cell=cell,
                        arm=arm,
                        x=x.tolist(),
                        c=c.tolist(),
                        y=y[0].tolist(),
                        v=v[0].tolist(),
                        results={k: a[0].tolist() for k, a in rows.items()},
                    )
                )
            print(phase, cell, arm, flush=True)
    (folder / "scores.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    if audit:
        (folder / "witnesses.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    study(sys.argv[1], Path(sys.argv[2]))
