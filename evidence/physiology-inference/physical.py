"""Gaussian working models and simulation of the contrast conditional on residual direction."""
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, softmax, stdtr, stdtrit
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'ordinary-inference'
sys.path.insert(0, str(BASE))
from designs import CELLS, IDS, design
from broader import matrix
from diagnose import weights
from finite import LAWS, hull

ALPHA = .05
CONTROL = [(0., 0.), (.4, 0.), (.45, .25), (.7, -.2), (.8, .6), (.95, 0.), (.99, 0.)]
BREATH = [.18, .22, .255, .286, .32, .36, .40]
HEART = [.82, .94, 1.016, 1.12, 1.28, 1.44]


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def fixed(name):
    i = IDS.index(name)
    x, c, spec, _ = design(CELLS[i], i)
    return Geometry(x, c, spec, CELLS[i].tr)


@dataclass
class Geometry:
    x: np.ndarray
    c: np.ndarray
    spec: dict
    tr: float

    def __post_init__(self):
        self.n, p = self.x.shape
        self.d = self.n - p
        rows = np.array(self.spec['rows'])
        lengths = self.spec['lengths']
        if (self.d < 2 or rows.shape != (self.n,) or self.c.shape != (p,)
                or self.tr <= 0 or np.any(np.diff(rows) <= 0) or rows[0] < 0
                or rows[-1] >= sum(lengths) or min(lengths) < 1
                or np.linalg.matrix_rank(self.x) != p or not np.linalg.norm(self.c)):
            raise ValueError('invalid fixed geometry')
        run = np.searchsorted(np.cumsum(lengths), rows, side='right')
        self.same = run[:, None] == run
        self.time = self.tr * np.abs(rows[:, None] - rows)
        self.student = float(stdtrit(self.d, .975))
        self.c4 = np.exp(gammaln((self.d+1)/2) - gammaln(self.d/2)) * np.sqrt(2/self.d)

    def cov(self, label):
        if isinstance(label, str) or not isinstance(label[0], str):
            return matrix(label, self.spec, self.tr)
        # Each component is (variance fraction, time constant in seconds,
        # frequency in Hz). A zero time constant requests independent noise.
        if label[0] != 'sum':
            raise ValueError(label)
        value = np.zeros((self.n, self.n))
        total = 0.
        for w, tau, hz in label[1:]:
            if not (0 <= w <= 1 and tau >= 0 and hz >= 0):
                raise ValueError('invalid covariance component')
            total += w
            if tau == 0:
                value.flat[::self.n+1] += w
            else:
                value += w*np.exp(-self.time/tau)*np.cos(2*np.pi*hz*self.time)
        if abs(total-1.) > 1.e-10:
            raise ValueError('variance fractions')
        return value*self.same


def slow(w, short=3., long=50., white=0.):
    return ('sum', (white, 0., 0.), (1-white-w, short, 0.), (w, long, 0.))


def line(w, freq, tau=12., tau0=4., ratio=.4):
    return ('sum', ((1-w)*(1-ratio), 0., 0.), ((1-w)*ratio, tau0, 0.), (w, tau, freq))


def pulse(w, freq):
    return line(w, freq, 18., 5., .5)


def library(breath=BREATH, heart=HEART):
    return (CONTROL + ['pink', 'fractional', 'long_short', 'persistent_white'] +
            [slow(a) for a in (0., .15, .3, .4, .6)] +
            [line(w, f) for f in breath for w in (.12, .25, .4)] +
            [pulse(w, f) for f in heart for w in (.15, .3)])


class Fit:
    """Known-covariance GLS. Never conditions on a simulated truth during application."""

    def __init__(self, geom, cov):
        self.geom = geom
        self.g, self.unit, self.proj, self.offset = weights(geom.x, geom.c, cov)
        if not np.isfinite(self.unit) or self.unit <= 0:
            raise ValueError('invalid contrast geometry')

    def sd(self, y):
        z = self.proj @ y
        return np.sqrt(np.einsum('ij,ij->j', z, z)/self.geom.d)

    def evaluate(self, y):
        return self.g@y, self.unit*self.sd(y)


class Library:
    def __init__(self, geom, labels):
        self.geom, self.labels = geom, labels
        self.j = len(labels)
        self.fits = [Fit(geom, geom.cov(v)) for v in labels]
        self.units = np.array([f.unit for f in self.fits])
        self.coef = np.stack([f.g for f in self.fits])
        self.offset = np.array([f.offset for f in self.fits])

    def metrics(self, y):
        e = self.coef@y
        scale = np.array([f.sd(y) for f in self.fits])
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError('degenerate residual variance')
        score = -.5*self.offset[:, None] - self.geom.d*np.log(scale)
        return e, self.units[:, None]*scale, score

    def project(self, y, temperature=1., prior=None):
        e, se, score = self.metrics(y)
        logweight = score/temperature
        if prior is not None:
            logweight += np.log(prior)[:, None]
        w = softmax(logweight, axis=0)
        return np.sum(e*w, axis=0), w*se

    def directions(self, truth, z, **kwargs):
        cov = self.geom.cov(truth) if not isinstance(truth, np.ndarray) else truth
        y = np.linalg.cholesky(cov) @ z
        actual = Fit(self.geom, cov)
        e, s = actual.evaluate(y)
        h, a = self.project(y, **kwargs)
        return (h-e)/s, a/s


def tail(df, shift, radius):
    return stdtr(df, shift-radius) + stdtr(df, -shift-radius)


class Training:
    def __init__(self, lib, labels, innovations, **kwargs):
        self.lib = lib
        self.labels = labels
        self.geom = g = lib.geom
        self.m = innovations.shape[1]
        self.k = len(labels)
        self.shift = np.empty((self.k, self.m))
        self.ratio = np.empty((self.k, self.m, lib.j))
        for i, truth in enumerate(labels):
            d, a = lib.directions(truth, innovations, **kwargs)
            self.shift[i] = d
            self.ratio[i] = a.T
        self.a = self.ratio.mean(axis=1) * (g.c4 / np.sqrt(1.+(self.shift**2).mean(axis=1)))[:, None]

    def factors(self, ridge=.005):
        j = self.lib.j
        delta = np.linalg.solve(self.a.T@self.a+ridge*np.eye(j), self.a.T@(1-self.a.sum(axis=1)))
        return np.clip(1.+delta, .45, 2.)

    def solve(self, ridge=.003, penalty=1., target=.05):
        g = self.geom
        j = self.lib.j
        constant = np.exp(gammaln((g.d+1)/2)-gammaln(g.d/2))/np.sqrt(g.d*np.pi)
        student = g.student
        def pdf(x):
            return constant*(1.+x*x/g.d)**(-.5*(g.d+1))
        def residual(z):
            rad = self.ratio@(student*z)
            p = tail(g.d, self.shift, rad).mean(axis=1)
            return np.r_[(p-target)*np.where(p>target, penalty, 1.)/.25,
                         np.sqrt(ridge)*(z-1.)]
        def jac(z):
            rad = self.ratio@(student*z)
            coeff = pdf(self.shift-rad)+pdf(-self.shift-rad)
            a = np.einsum('ijk,ij->ik',self.ratio,coeff)*(-student/self.m/.25)
            if penalty != 1.:
                p = tail(g.d,self.shift,rad).mean(axis=1)
                a[p>target] *= penalty
            return np.vstack((a,np.sqrt(ridge)*np.eye(j)))
        fit = least_squares(residual, np.ones(j), jac=jac, bounds=(.45, 2.8), max_nfev=70)
        return fit.x*student, dict(success=bool(fit.success), optimality=float(fit.optimality),
                                   iterations=fit.nfev, loss=float(fit.cost))

    def risk(self, critical):
        return tail(self.geom.d, self.shift, self.ratio@critical).mean(axis=1)


def multiplier(df, shift, width, alpha=.05):
    """Conservative finite-bank correction. Use the upper end of the bracket."""
    m = shift.size
    allowed = (m+1)*alpha - 1.
    if allowed <= 0 or not np.isfinite(width).all() or not (width>0).all():
        raise ValueError('insufficient calibration support or invalid radii')
    def safe(a):
        return tail(df, shift, a*width).sum() <= allowed-1.e-10
    lo, hi = 0., 1.
    while not safe(hi):
        hi *= 2
        if hi > 64:
            raise ValueError('unresolved protective multiplier')
    for _ in range(27):
        mid = (lo+hi)/2
        if safe(mid):
            hi = mid
        else:
            lo = mid
    if not safe(hi):
        raise ValueError('failed root bracket')
    return hi
