"""Out-of-family control. Change only the AR coefficients off the target set."""
from dataclasses import dataclass
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from analyze import sha
from native import ROOT
from simulation import task, SHAPE, spatial_innovations

N, TR = 180, 1.5
MASK = np.ones(SHAPE, bool)
SPACING = np.repeat(2.5, 3)
SEED = 5131520
P = 6
SITES = 54
X = task(N, TR, 0.0, [SEED, 0])


def field(rng):
    # Convolve padded independent innovations, with exact unit marginal variance.
    h = np.arange(-7, 8, dtype=float)
    w = np.exp(-0.5 * (h / 2.0) ** 2)
    w /= np.linalg.norm(w)
    u = rng.standard_normal((P, *(d + len(h) - 1 for d in SHAPE)))
    for i, d in enumerate(SHAPE, 1):
        z = u.swapaxes(0, i)
        u = sum(v * z[j : j + d] for j, v in enumerate(w)).swapaxes(0, i)
    base = np.array([0.30, -0.01, 0.0, -0.04, 0.0, 0.0])
    span = np.array([0.56, 0.36, 0.27, 0.21, 0.15, 0.13])
    return base + span * np.tanh(u.reshape(P, -1).T)


def series(kappa, z):
    # Reflection coefficients -> stationary autocorrelation and AR weights.
    # During startup the optimal prediction has only i available lags.
    assert len(z) == N and np.max(abs(kappa)) < 1.0
    y = np.empty_like(z)
    y[0] = z[0]
    v = np.ones(len(kappa))
    rho = np.ones((len(kappa), 25))
    phi = np.empty((len(kappa), 0))
    for k in range(1, P + 1):
        a = kappa[:, k - 1]
        rho[:, k] = (phi * rho[:, 1:k][:, ::-1]).sum(axis=1) + a * v
        phi = np.column_stack([phi - a[:, None] * phi[:, ::-1], a])
        v *= 1.0 - a**2
        y[k] = np.einsum("ji,ij->j", phi, y[:k][::-1]) + np.sqrt(v) * z[k]
    sd = np.sqrt(v)
    for k in range(P + 1, N):
        y[k] = np.einsum("ji,ij->j", phi, y[k - P : k][::-1]) + sd * z[k]
    for k in range(P + 1, rho.shape[1]):
        rho[:, k] = (phi * rho[:, k - P : k][:, ::-1]).sum(axis=1)
    return phi, rho, y


@dataclass
class Pair:
    ids: np.ndarray
    phi: np.ndarray
    rho: np.ndarray
    images: tuple
    innovations: np.ndarray
    errors: np.ndarray

    def fingerprint(self):
        return [sha(a) for a in (self.ids, self.phi, self.rho, *self.images)]


def draw(index, verification=False):
    rng = np.random.default_rng([SEED, 1 if verification else 2, index])
    k = field(rng)
    n = len(k)
    ids = np.sort(rng.choice(n, size=SITES, replace=False))
    others = np.setdiff1d(np.arange(n), ids)
    mixed = k.copy()
    mixed[others] = k[rng.permutation(others)]
    assert np.array_equal(mixed[ids], k[ids])
    z = spatial_innovations(rng, N, 0.30)
    base = rng.uniform(9500.0, 10500.0, n)
    scale = rng.uniform(48.0, 110.0, n)
    # Same temporal nuisance, no signal on the contrast of interest.
    mean = base + X[:, [1]] * rng.uniform(-1.5, 1.5, n) * scale
    images = []
    for f in [k, mixed]:
        phi, rho, y = series(f, z)
        images.append((mean + scale * y).astype("<f4"))
    assert np.array_equal(images[0][:, ids], images[1][:, ids])
    return Pair(ids, phi[ids], rho[ids], tuple(images), z[:, ids], y[:, ids])


def check_generator():
    m = draw(0, True)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        np.savetxt(folder / "ar.txt", m.phi)
        np.savetxt(folder / "z.txt", m.innovations)
        subprocess.run(["Rscript", ROOT / "continuous.R"], cwd=folder, check=True)
        acf = np.loadtxt(folder / "acf.txt")
        y = np.loadtxt(folder / "samples.txt")
    error = float(np.max(abs(acf - m.rho)))
    simulation = float(np.max(abs(y - m.errors)))
    assert error < 1e-11 and simulation < 1e-10
    return dict(
        max_acf=error, max_series=simulation, reference=m.fingerprint(), design=sha(X)
    )
