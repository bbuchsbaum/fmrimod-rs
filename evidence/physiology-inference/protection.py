"""Finite-bank protection and a subdivision bound for *continuous* mixture weights."""
from dataclasses import dataclass
from functools import partial
import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import stdtr

from physical import Library, Training, CONTROL, BREATH, HEART, slow, line, pulse, multiplier, tail
from optimizer import constrain

ALPHA = .05
SLACK = .0015


def curvature(eigen):
    # For an affine covariance path, the squared L2 norm of the normalized
    # second derivative of the Gaussian density is convex along the path.
    def bound(e):
        z = e*e
        return np.sqrt(.5*z.sum()**2 + z@z)
    return float(max(bound(eigen-1.), bound(1.-1./eigen)))


def cells(left, right, slack=SLACK):
    """Partition an affine positive-definite segment, allowing a scale per cell."""
    eigen = eigvalsh(right, left)
    if not (np.isfinite(eigen).all() and eigen[0] > 0 and 0 < slack < ALPHA):
        raise ValueError('invalid segment or margin')
    e = eigen-1.
    limit = (8.*slack/np.sqrt(ALPHA*(1.-ALPHA)))*(1.-1.e-6)
    def evaluate(a,b):
        lam = (1.+b*e)/(1.+a*e)
        # The relative scaling changes the speed along the same ratios of covariances.
        scale = np.exp(-np.log(lam).mean())
        return curvature(scale*lam), float(scale)
    start = 0.
    result = []
    while start < 1.:
        lo, hi = start, 1.
        if evaluate(start, hi)[0] <= limit:
            lo = hi
        else:
            for _ in range(26):
                middle = (lo+hi)/2
                if evaluate(start,middle)[0] <= limit:
                    lo = middle
                else:
                    hi = middle
        norm, scale = evaluate(start, lo)
        if norm > limit or lo <= start+1.e-10 or len(result) > 20000:
            raise ArithmeticError('unresolved curvature bound')
        result.append((start, lo, norm, scale))
        start = lo
    return result


def family(mode, upper=.60, breath=.286, heart=1.016):
    """Fitting grid and independent-of-outcomes amplitude tracks within a family."""
    if mode not in ('population','paired','extended','drift','broad','earlier'):
        raise ValueError('unknown family')
    if mode=='earlier':
        from finite import LAWS
        return LAWS, []
    frequencies = BREATH if mode in ('population','broad') else [breath]
    pulses = HEART if mode in ('population','broad') else [heart]
    extra = ['pink','fractional','long_short','persistent_white'] if mode in ('broad','extended') else []
    if mode=='drift':
        frequencies, pulses = [], []
    # A single fit for all target voxels. Track membership is never needed by the fit.
    grid = [*CONTROL,*extra]
    paths = []
    def add(title, values):
        paths.append((title,values[0],values[-1]))
        for shape in values:
            if shape not in grid:
                grid.append(shape)
    add('drift', [slow(upper*a) for a in (0.,.25,.5,2/3,1.)])
    for j,f in enumerate(frequencies):
        # A common zero-weight shape is represented once for all frequencies.
        add(f'breathing-{j}',[line(0.,0.),line(.12,f),line(.25,f),line(.4,f)])
    for j,f in enumerate(pulses):
        add(f'cardiac-{j}',[pulse(0.,0.),pulse(.15,f),pulse(.3,f)])
    return grid, paths


def anchors(geom, labels, paths, slack):
    # Calibrate every fitted shape and also subdivisions of each declared path.
    # Two paths can share an endpoint. A single common slack covers all cells.
    for i, label in enumerate(labels):
        yield ('fit',i), geom.cov(label), None
    for name, left, right in paths:
        if left not in labels or right not in labels:
            raise ValueError('endpoints absent from calibration')
        a, b = geom.cov(left), geom.cov(right)
        segment = cells(a,b,slack)
        for j,(t, _, _, _) in enumerate(segment):
            if j:
                yield (name,t), (1.-t)*a+t*b, None
        yield (name,1.), None, segment


@dataclass
class Protected:
    library: Library
    critical: np.ndarray
    scale: float
    factor: np.ndarray
    receipt: dict

    def evaluate(self, y):
        e, a = self.library.project(y)
        return e, (self.scale*self.critical)@a, self.factor@a


def protect(lib, paths, critical, noise, slack=SLACK):
    g = lib.geom
    scale = 1.
    details = []
    curves = {}
    for key,cov,parts in anchors(g,lib.labels,paths,slack):
        if parts is not None:
            curves[key[0]] = parts
            continue
        shift, ratio = lib.directions(cov,noise)
        width = critical @ ratio
        # The pointwise condition must hold even at shapes between fit knots.
        allowed = (len(shift)+1)*(ALPHA-slack)-1.
        initial = float(tail(g.d,shift,width).sum())
        if initial <= allowed-1.e-10:
            bound = 1.
        else:
            bound = multiplier(g.d, shift, width, ALPHA-slack)
        scale = max(scale,bound)
        details.append([list(key),initial/len(shift),bound])
    return scale, dict(curves=curves, anchors=details, margin=slack,
                       draws=noise.shape[1], scale=scale)


def prepare(geom, grid, paths, learning, calibration, slack=SLACK,
            mode='squared', train_shapes=None):
    lib = Library(geom,grid)
    basis = grid if train_shapes is None else train_shapes
    train = Training(lib, basis, learning)
    factor = train.factors()
    critical, diag = constrain(train,goal=.05-slack-.0005,mode=mode)
    if not np.isfinite(critical).all() or (critical<=0).any():
        raise ArithmeticError('invalid preliminary widths')
    scale, report = protect(lib, paths, critical, calibration, slack)
    report.update(optimizer=diag, multipliers=critical.tolist(), factors=factor.tolist(),
                  grid=grid, training=learning.shape[1], max_se_error=float(np.max(abs(train.a@factor-1.))))
    return Protected(lib,critical,scale,factor,report)
