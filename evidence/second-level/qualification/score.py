"""Apply SL1 gates to complete raw artifacts without selection."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy import stats
from run import ROOT, PRIMARY, STRESS, PEERS, REPEAT, ARMS, digest

D = ROOT / "evaluation"


def wilson(n, k):
    if not n:
        return [0.0, 1.0]
    z = stats.norm.ppf(0.975)
    p = k / n
    center = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(center + s * half) / (1 + z * z / n) for s in [-1, 1]]


def rate(z, ok):
    k = int(z.sum())
    n = int(ok.sum())
    return dict(
        count=k, all=k / len(z), conditional=k / n if n else None, ci=wilson(n, k)
    )


def gate(r, low, high):
    if (
        r["conditional"] is None
        or not low <= r["conditional"] <= high
        or not low <= r["all"] <= high
    ):
        return "fail"
    return "pass" if low <= r["ci"][0] <= r["ci"][1] <= high else "inconclusive"


def power_bound(a, b):
    x = a.astype(int) - b.astype(int)
    plus = int((x > 0).sum())
    minus = int((x < 0).sum())
    n = len(x)
    alpha = 0.05 / 24
    delta = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    lower = delta - stats.norm.isf(alpha) * se
    if plus + minus < 30:
        lo = stats.beta.ppf(alpha / 2, plus, n - plus + 1) if plus else 0
        hi = stats.beta.isf(alpha / 2, minus + 1, n - minus) if minus < n else 1
        lower = lo - hi
    return dict(
        delta=delta,
        se=se,
        lower=lower,
        wins=plus,
        losses=minus,
        decision="pass"
        if lower > -0.02
        else "fail"
        if delta <= -0.02
        else "inconclusive",
    )


def oracle(cell, data):
    # Assemble the entire marginal covariance from the fitted components.
    slope = cell != "ri30"
    j = int(slope)
    errors = []
    sizes = [2 if cell == "unequal_visits" and i % 3 == 0 else 3 for i in range(30)]
    for row, y in zip(data["visits"], data["sample"]):
        if not np.isfinite(row[0]):
            continue
        g = np.array([[row[5], row[6]], [row[6], row[2]]])[: j + 1, : j + 1]
        x = np.column_stack([np.ones(3), [-1.0, 0.0, 1.0]])[:, : j + 1]
        v = np.kron(np.eye(30), x @ g @ x.T + (0.25 + row[3]) * np.eye(3) + 0.05)
        idx = np.concatenate([np.arange(m) + i * 3 for i, m in enumerate(sizes)])
        v = v[np.ix_(idx, idx)]
        xx = np.tile(x, (30, 1))[idx]
        yy = y.ravel()[idx]
        a = np.linalg.solve(v, xx)
        info = xx.T @ a
        cov = np.linalg.inv(info)
        beta = cov @ a.T @ yy
        res = yy - xx @ beta
        obj = (
            np.linalg.slogdet(v)[1]
            + np.linalg.slogdet(info)[1]
            + res @ np.linalg.solve(v, res)
        ) / 2
        expected = np.array([beta[j], np.sqrt(cov[j, j]), obj])
        errors.append(
            float(np.max(abs(row[[0, 1, 4]] - expected) / (1 + abs(expected))))
        )
    assert max(errors) < 1e-9
    return dict(checked=len(errors), max_error=max(errors))


def rows(cell, arm):
    stem = f"{cell}-{arm}"
    file = D / (stem + ".npz")
    data = np.load(file)
    raw = {}
    diag = {}
    if cell in REPEAT:
        z = data["visits"]
        diag.update(
            oracle=oracle(cell, data),
            failures=json.loads(str(data["failures"])),
            input_hash=str(data["input_hash"]),
            observations=80 if cell == "unequal_visits" else 90,
            rank=1 if cell == "ri30" else 2,
        )
        for student in (False, True):
            if student and cell == "unequal_visits":
                continue
            b, s = z[:, 7:9].T if student else z[:, :2].T
            h = (stats.t.ppf(0.975, 29) if student else stats.norm.ppf(0.975)) * s
            p = z[:, 9] if student else 2 * stats.norm.sf(abs(b / s))
            raw["participant" if student else "plugin"] = np.column_stack(
                (b, s, b / s, p, b - h, b + h, z[:, 2])
            )
    else:
        raw = {key: data[key] for key in ("PM-mKH", "REML-mKH", "OLS", "DL-z", "FE-z")}
        diag.update(
            failures={
                k: v["failures"] for k, v in json.loads(str(data["receipt"])).items()
            },
            observations=len(data["x"]),
            rank=int(np.linalg.matrix_rank(data["x"])),
            invalid_cohorts=int((~data["valid"]).sum()),
        )
        if "ar" in data.files:
            z = data["ar"]
            diag.update(
                ar_errors=json.loads(str(data["ar_failures"])),
                ar_attempts=z.shape[0] * z.shape[1],
                ar_delivered=int(np.isfinite(z[:, :, 2]).sum()),
                mean_phi=float(np.nanmean(z[:, :, 2])),
            )
            raw["specified"] = data["specified"]
        if cell in PRIMARY:
            for peer in PEERS:
                raw[peer] = np.load(D / f"{stem}-{peer}.npy")
    return raw, float(data["truth"]), diag


def score(cell):
    rec = {}
    events = {}
    details = {}
    candidate = (
        "participant"
        if cell in REPEAT
        else "REML-mKH"
        if cell in ("est30", "ar30", "ar95")
        else "PM-mKH"
    )
    if cell == "unequal_visits":
        candidate = "plugin"
    tau = {
        "boundary": 0.0,
        "visit_boundary": 0.0,
        "slope30": 0.2,
        "unequal_visits": 0.2,
    }.get(cell, 0.4)
    for arm in ARMS:
        raw, truth, details[arm] = rows(cell, arm)
        for name, a in raw.items():
            assert len(a) == (10000 if cell in PRIMARY else 1000)
            peer = name in PEERS
            p = a[:, 2 if peer else 3]
            ok = np.isfinite(a).all(1) & (p >= 0) & (p <= 1)
            if not peer:
                ok &= (a[:, 1] > 0) & (a[:, 5] >= a[:, 4])
                if a.shape[1] > 6:
                    ok &= a[:, 6] >= 0
            hit = ok & (p <= 0.05)
            events[name, arm] = (hit, ok)
            e = a[ok, 0] - truth
            r = dict(
                n=len(a),
                delivered=int(ok.sum()),
                delivery=rate(ok, np.ones(len(a), bool)),
                reject=rate(hit, ok),
                bias=float(e.mean()) if len(e) else None,
                rmse=float(np.sqrt((e**2).mean())) if len(e) else None,
            )
            if not peer:
                r.update(
                    coverage=rate(ok & (a[:, 4] <= truth) & (a[:, 5] >= truth), ok),
                    width=float(np.mean(a[ok, 5] - a[ok, 4])) if len(e) else None,
                )
                if a.shape[1] > 6 and len(e):
                    r["boundary"] = float((a[ok, 6] == 0).mean())
                    if cell not in ("unequal", "extreme", "precision", "influential"):
                        r["tau2_bias"] = float(a[ok, 6].mean() - tau)
            rec.setdefault(name, {})[arm] = r
    pairs = {}
    for name, result in rec.items():
        tests = [gate(result["null"]["reject"], 0.04, 0.06)]
        tests += [
            "pass" if result[a]["delivered"] / result[a]["n"] >= 0.999 else "fail"
            for a in ARMS
        ]
        if name not in PEERS:
            tests += [gate(result[a]["coverage"], 0.94, 0.96) for a in ARMS]
        result["gates"] = tests
        if name == candidate:
            continue
        a, b = events[candidate, "signal"]
        c, d = events[name, "signal"]
        pair = power_bound(a, c | ~d)
        pair["eligible"] = name in PEERS and all(x == "pass" for x in tests)
        pair["joint_delivery"] = int((b & d).sum())
        pair["null_delta"] = float(
            events[candidate, "null"][0].mean() - events[name, "null"][0].mean()
        )
        pairs[name] = pair
    gates = rec[candidate]["gates"] + [
        p["decision"] for p in pairs.values() if p["eligible"]
    ]
    verdict = (
        "stress"
        if cell not in PRIMARY
        else "fail"
        if "fail" in gates
        else "inconclusive"
        if "inconclusive" in gates
        else "pass"
    )
    return dict(
        candidate=candidate, decision=verdict, details=details, scores=rec, pairs=pairs
    )


def main(dest):
    out = {cell: score(cell) for cell in PRIMARY + STRESS}
    for cell, r in out.items():
        z = r["scores"][r["candidate"]]
        print(
            cell,
            r["decision"],
            *[
                round(x["all"] * 100, 2)
                for x in (
                    z["null"]["reject"],
                    z["signal"]["coverage"],
                    z["signal"]["reject"],
                )
            ],
            [
                (k, round(p["lower"] * 100, 2))
                for k, p in r["pairs"].items()
                if p["eligible"]
            ],
        )
    (dest / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    files = sorted([*D.glob("*.npz"), *D.glob("*.npy")])
    assert len(files) == 90
    (dest / "raw.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in files))
    (dest / "native.json").write_text(
        json.dumps(
            {p.stem: json.loads(p.read_text()) for p in sorted(D.glob("*.json"))},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
