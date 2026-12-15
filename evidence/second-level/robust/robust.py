"""SL1 exploratory sensitivity analyses. No implicit method selection."""
from pathlib import Path
import sys
import json
import tempfile
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "development"), str(ROOT / "native")]
import study
import native

STRESS = (
    "clean",
    "unequal",
    "tails",
    "extreme",
    "precision",
    "linked",
    "missing",
    "influential",
)


def generate(phase, cell, arm, k):
    n = 30
    x, c, signal = study.design(
        "unequal"
        if cell == "unequal"
        else "adj30"
        if cell == "influential"
        else "mean30",
        n,
    )
    theta = signal if arm == "signal" else 0.0
    beta = c * theta / (c @ c)
    if cell == "influential":
        x[-1, 1] = 8.0
        x[:, 1] -= x[:, 1].mean()
        beta[1:] = [0.3, -0.2]
    y = np.empty((k, n))
    v = np.empty_like(y)
    for i in range(k):
        rng = np.random.default_rng(study.seed(phase, cell, arm, i))
        vi = rng.uniform(0.1, 1.1, n)
        tau = np.where(x[:, 0] == 1, 0.1, 0.9) if cell == "unequal" else 0.4
        b = rng.standard_normal(n) * np.sqrt(tau)
        if cell == "tails":
            b = rng.standard_t(3, n) * np.sqrt(0.4 / 3)
        if cell == "linked":
            # Sampling uncertainty depends on the underlying effect.
            vi = np.where(b > 0, 0.1, 1.1)
        y[i] = x @ beta + b + np.sqrt(vi) * rng.standard_normal(n)
        if cell in ("extreme", "precision", "influential"):
            y[i, -1] += rng.choice([-6.0, 6.0])
        if cell == "precision":
            vi[-1] *= 0.001
        v[i] = vi
    keep = np.arange(30)
    if cell == "missing":
        keep = np.delete(keep, [3, 9, 17])
    return (
        x[keep],
        c,
        y[:, keep].astype("f4").astype(float),
        v[:, keep].astype("f4").astype(float),
        theta,
    )


def infer(b, s2, df):
    if np.any(s2 <= 0) or np.any(df <= 0):
        raise ValueError("unidentified uncertainty")
    s = np.sqrt(s2)
    h = t.ppf(0.975, df) * s
    return np.column_stack((b, s, b / s, 2 * t.sf(abs(b / s), df), b - h, b + h))


def groups(x):
    if (
        x.shape[1] not in (1, 2)
        or not np.isin(x, [0.0, 1.0]).all()
        or not np.all(x.sum(1) == 1)
        or min(x.sum(0)) < 2
    ):
        raise ValueError("need disjoint identified means")
    return [col == 1 for col in x.T]


def combine(c, parts):
    means, s2, df = map(np.stack, zip(*parts))
    var = c[:, None] ** 2 * s2
    return infer(c @ means, var.sum(0), var.sum(0) ** 2 / (var**2 / df).sum(0))


def separate(x, c, y, v):
    parts = []
    weight = np.zeros_like(y)
    us = []
    for scale, g in zip(c, groups(x), strict=True):
        n = g.sum()
        z = study.rust(np.ones((n, 1)), np.ones(1), y[:, g], v[:, g], ("PM-mKH",))[0][
            "PM-mKH"
        ]
        w = 1 / (v[:, g] + z[:, 6, None])
        weight[:, g] = scale * w / w.sum(1, keepdims=True)
        parts.append((z[:, 0], z[:, 1] ** 2, np.full(len(z), n - 1)))
        us.append(z[:, 6])
    return combine(c, parts), weight, np.stack(us, axis=1)


def trimmed(x, c, y):
    # Yuen's 20% trimmed means. The winsorized variance uses all ranks.
    parts = []
    influence = np.zeros_like(y)
    for scale, g in zip(c, groups(x), strict=True):
        a = y[:, g]
        n = g.sum()
        d = n // 5
        h = n - 2 * d
        b = np.sort(a)
        w = a.clip(b[:, d, None], b[:, n - d - 1, None])
        mu = b[:, d : n - d].mean(1)
        parts.append(
            (mu, w.var(1, ddof=1) * (n - 1) / (h * (h - 1)), np.full(len(a), h - 1))
        )
        influence[:, g] = scale * (w - w.mean(1, keepdims=True)) / h
    return combine(c, parts), influence


def outliers(x, c, y, v):
    ids = [f"sub{i:03d}" for i in range(len(x))]
    mask = np.ones((10, 10, len(y) // 100), bool)
    design = {1: "mean", 2: "diff", 3: "adj"}[len(c)]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "native"
        native.prepare(f, ids, x, c, y.T, v.T, mask, design_ids=ids)
        for name, fn in [
            ("FLAME1-io", lambda: native.flame(f, mask, "flame1", outliers=True)),
            (
                "MEMA-laplace",
                lambda: native.mema(f, mask, design, ids, x, outliers=True),
            ),
        ]:
            try:
                b, stat, p = fn()
                yield name, np.column_stack((b, stat, p))
            except Exception:
                for log in f.glob("*.log"):
                    print(log.name, log.read_text()[-850:])
                raise


def run(dest):
    records = []
    witnesses = []
    assert native.pins() == json.loads((ROOT / "native/pins.json").read_text())
    for cell in STRESS:
        for arm in ("null", "signal"):
            x, c, y, v, target = generate("dev", cell, arm, 500)
            rows = study.rust(x, c, y, v, ("PM-mKH", "REML-mKH"))[0]
            diag = {}
            for name, a in rows.items():
                b, _, _, _, l = study.gls(x, c, y, v, a[:, 6])
                weight = l @ c
                np.testing.assert_allclose(b, a[:, 0], atol=1e-9)
                diag[name] = dict(
                    weight=weight[0].tolist(),
                    max_abs_weight=float(np.abs(weight).max(1).mean()),
                    last_abs_weight=float(abs(weight[:, -1]).mean()),
                )
            if len(c) < 3:
                rows["Yuen"], inf = trimmed(x, c, y)
                diag["Yuen"] = dict(
                    influence=inf[0].tolist(),
                    max_abs_influence=float(np.abs(inf).max(1).mean()),
                )
                if len(c) == 2:
                    rows["separate"], w, u = separate(x, c, y, v)
                    diag["separate"] = dict(
                        weight=w[0].tolist(), mean_tau=u.mean(0).tolist()
                    )
                    np.testing.assert_allclose(
                        (w * y).sum(1), rows["separate"][:, 0], atol=1e-9
                    )
                for key, fn in [
                    ("Yuen", lambda a, b, g: trimmed(g, c, a)[0]),
                    ("separate", lambda a, b, g: separate(g, c, a, b)[0]),
                ]:
                    if key in rows:
                        z = fn(-y[:, ::-1] * 2, v[:, ::-1] * 4, x[::-1])
                        np.testing.assert_allclose(
                            z[:, [0, 1, 2, 3]],
                            rows[key][:, :4] * [-2, 2, -1, 1],
                            atol=1e-9,
                        )
            witnesses.append(
                dict(
                    cell=cell,
                    arm=arm,
                    y=y[0].tolist(),
                    v=v[0].tolist(),
                    diag=diag,
                    outputs={k: a[0].tolist() for k, a in rows.items()},
                )
            )
            if cell in (
                "clean",
                "tails",
                "extreme",
                "precision",
                "linked",
                "influential",
            ):
                rows.update(outliers(x, c, y, v))
            for name, z in rows.items():
                ok = np.isfinite(z).all(1)
                a = z[ok]
                p = a[:, 2 if z.shape[1] == 3 else 3]
                assert ((p >= 0) & (p <= 1)).all()
                rec = dict(
                    cell=cell,
                    arm=arm,
                    method=name,
                    attempts=len(z),
                    delivered=len(a),
                    bias=float((a[:, 0] - target).mean()),
                    rmse=float(np.sqrt(np.mean((a[:, 0] - target) ** 2))),
                    reject=int((p <= 0.05).sum()),
                )
                if z.shape[1] >= 6:
                    rec.update(
                        width=float((a[:, 5] - a[:, 4]).mean()),
                        cover=int(((a[:, 4] <= target) & (target <= a[:, 5])).sum()),
                    )
                records.append(rec)
            print(cell, arm, flush=True)
    for key, obj in [("scores", records), ("diagnostics", witnesses)]:
        (dest / (key + ".json")).write_text(
            json.dumps(obj, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    for bad in [np.ones((5, 2)), np.eye(2), np.zeros((4, 1))]:
        try:
            groups(bad)
        except ValueError:
            continue
        raise AssertionError("unidentified group")
    run(Path(sys.argv[1]))
