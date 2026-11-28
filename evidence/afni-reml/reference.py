#!/usr/bin/env python3
"""Independent dense f64 reference and deterministic Rust fixture generator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def retained_times(run_lengths, rows):
    return np.searchsorted(np.cumsum(run_lengths), rows, side="right")


def correlation(a, b, run_lengths, rows, cutoff=None):
    """Construct a stationary ARMA correlation, optionally with AFNI bandwidth."""
    rows = np.asarray(rows)
    lag = np.abs(rows[:, None] - rows[None, :])
    runs = retained_times(run_lengths, rows)
    nonzero = (lag > 0) & (runs[:, None] == runs[None, :])
    lam = (a + b) * (1 + a * b) / ((a + b)**2 + (1 - a) * (1 + a))
    if cutoff is not None:
        if abs(lam) < cutoff:
            return np.eye(len(rows))
        bandwidth = 1 + int(np.ceil(np.log(cutoff / abs(lam)) / np.log(abs(a)))) if a else 1
        nonzero &= lag <= bandwidth
    result = np.eye(len(rows))
    result[nonzero] = lam * np.power(a, lag[nonzero] - 1)
    return result


def design_basis(x, relative_tolerance=1e-12):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > relative_tolerance * s[0]
    return u[:, keep], (vt[keep, :].T / s[keep]), vt[keep, :]


def dense_fit(x, y, cov, contrasts, baseline=(), basis=None, offset=None):
    """Fit in the original design's identifiable subspace using dense Cholesky."""
    u, lift, vt = design_basis(x) if basis is None else basis
    chol = np.linalg.cholesky(cov)
    xw = np.linalg.solve(chol, u)
    yw = np.linalg.solve(chol, y if offset is None else y - offset)
    # lstsq/SVD rather than the Rust QR projection and triangular solve.
    alpha = np.linalg.lstsq(xw, yw, rcond=None)[0]
    beta = lift @ alpha
    residual = yw - xw @ alpha
    rss = np.sum(residual**2, axis=0)
    rank = u.shape[1]
    df = len(u) - rank
    _, s, v = np.linalg.svd(xw, full_matrices=False)
    scaled = (lift @ v.T) / s
    unit_beta_cov = scaled @ scaled.T
    reported_beta = beta if offset is None else beta + lift @ (u.T @ offset)
    logdet = 2 * np.log(np.diag(chol)).sum()
    score = df * np.log(rss) + logdet + 2 * np.log(s).sum()
    tests = []
    for c in contrasts:
        c = np.atleast_2d(c)
        np.testing.assert_allclose(c @ vt.T @ vt, c, rtol=1e-11, atol=1e-11)
        reduced_constraint = c @ lift
        _, singular, vh = np.linalg.svd(reduced_constraint, full_matrices=True)
        df_num = int(np.sum(singular > 1e-12 * singular[0]))
        xr = xw @ vh[df_num:].T
        br = np.linalg.lstsq(xr, yw, rcond=None)[0]
        rss_reduced = np.sum((yw - xr @ br)**2, axis=0)
        effect = c @ beta
        variance = np.diag(c @ unit_beta_cov @ c.T)[:, None] * rss / df
        tests.append(dict(effect=effect, se=np.sqrt(variance), t=effect / np.sqrt(variance),
                          f=(rss_reduced - rss) / df_num / (rss / df), df=df_num))
    basew = np.linalg.solve(chol, x[:, baseline])
    base_beta, _, base_rank, _ = np.linalg.lstsq(basew, yw, rcond=1e-12)
    rss_base = np.sum((yw - basew @ base_beta)**2, axis=0)
    full_df = rank - base_rank
    return dict(beta=reported_beta, residual=residual, variance=rss / df, score=score,
                logdet=logdet, df=df, tests=tests, white_probe=np.linalg.solve(chol, y[:, 0]),
                full_f=(rss_base - rss) / full_df / (rss / df) if full_df else None)


def fixture():
    rng = np.random.default_rng(20261128)
    lengths = [22, 9, 29]
    rows = np.delete(np.arange(sum(lengths)), [0, 4, 5, 19, *range(22, 31), 31, 39, 40, 59])
    run = retained_times(lengths, rows)
    t = rows.astype(float)
    a_col, b_col = np.sin(t * .17), np.cos(t * .21)
    x = np.column_stack([run == 0, run == 1, run == 2, a_col, b_col, a_col + b_col])
    c = np.array([[0, 0, 0, 1, -1, 0], [0, 0, 0, 1, 1, 2]])
    contrasts = [c[:1], np.vstack([c, c[0] + c[1]])]
    candidates = [[0., 0.], [.5, 0.], [0., .6], [.6, .3], [-.4, -.5],
                  [.9, .9], [.99, .9], [.8, -.8]]
    y = x @ rng.normal(size=(6, len(candidates)))
    for i, (a, b) in enumerate(candidates):
        y[:, i] += np.linalg.cholesky(correlation(a, b, lengths, rows)) @ rng.normal(size=len(rows))
    y[:, -1] = .001 * rng.normal(size=len(rows))
    # Shift only by the common run intercept, which is in all test nulls.
    offset = np.zeros_like(y)
    offset[:, [1, -1]] = 1e4
    y += offset
    basis = design_basis(x)
    fits = [dense_fit(x, y, correlation(a, b, lengths, rows), contrasts, (0, 1, 2), basis, offset)
            for a, b in candidates]
    scores = np.array([f["score"] for f in fits])
    winners = np.argmin(scores, axis=0)
    return dict(schema=1, seed=20261128, numpy=np.__version__,
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                run_lengths=lengths, rows=rows, x=x, y=y, baseline=[0, 1, 2],
                candidates=candidates, contrasts=contrasts, scores=scores, winners=winners,
                fits=fits)


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(fixture(), default=encode, allow_nan=False) + "\n")
