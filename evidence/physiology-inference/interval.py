"""Experimental intervals for one prespecified full-rank contrast. No target tuning."""
from dataclasses import dataclass
import numpy as np

from physical import Geometry, digest
from protection import family, prepare

TRAIN = 1536
BANK = 2048
SUPPORTED = ('fixed','population','wider','cap45','earlier','no_lines')


def specification(mode, breath=.286, heart=1.016):
    if mode not in SUPPORTED:
        raise ValueError('unknown covariance family')
    if mode != 'fixed' and (breath != .286 or heart != 1.016):
        raise ValueError('individual frequencies require fixed mode')
    if not (.12 <= breath <= .45 and .65 <= heart <= 1.8):
        raise ValueError('frequency outside the prespecified measurement window')
    if mode=='earlier':
        return family('earlier')
    if mode=='wider':
        return family('extended')
    kind = dict(population='population',no_lines='drift').get(mode,'paired')
    grid,paths = family(kind, .45 if mode=='cap45' else .60, breath, heart)
    return grid+['pink','fractional'],paths


def geometry(x, c, lengths, rows, tr):
    x, c = np.array(x, dtype=float, copy=True), np.array(c, dtype=float, copy=True)
    times = np.asarray(rows)
    sizes = np.asarray(lengths)
    if (x.ndim != 2 or not x.size or x.shape[0]-x.shape[1]<2
            or not np.isfinite(x).all() or not np.isfinite(c).all()
            or not np.isfinite(tr) or tr <= 0
            or any(a.ndim!=1 or not a.size or a.dtype.kind not in 'iu' for a in (times,sizes))
            or np.min(sizes) <= 0 or any(int(j)<=int(i) for i,j in zip(times,times[1:]))
            or sum(map(int,sizes)) > 2**53):
        raise ValueError('invalid design, contrast, TR, run lengths or retained indices')
    g = Geometry(x,c,dict(lengths=sizes.tolist(),rows=times.tolist()),float(tr))
    if np.linalg.cond(x)>1.e8 or not np.isfinite(g.time).all():
        raise ValueError('ill-conditioned or nonfinite design geometry')
    return g


def supported(g, y):
    if y.ndim != 2 or y.shape[0] != g.n:
        raise ValueError('expected retained observations by targets')
    ok = np.isfinite(y).all(axis=0)
    if ok.any():
        q = np.linalg.qr(g.x)[0]
        vals = y[:,ok]
        size = np.max(abs(vals),axis=0)
        # Scale before taking a norm to avoid overflow at effectively constant columns.
        vals = vals/np.where(size>0,size,1.)
        norm = np.linalg.norm(vals,axis=0)
        ok[ok] = (np.linalg.norm(vals-q@(q.T@vals),axis=0) > 1.e-10*norm)
    return ok


@dataclass
class Interval:
    estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    diagnostic_se: np.ndarray
    delivered: np.ndarray


class Prepared:
    """One design and one bank. Supply fresh independent randomness, never try seeds on targets."""

    def __init__(self, g, seed, mode='fixed', breath=.286, heart=1.016):
        self.g = geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        grid, paths = specification(mode,breath,heart)
        streams = np.random.SeedSequence(seed).spawn(2)
        learning, calibration = [np.random.default_rng(stream).normal(size=(g.n,k))
                                 for stream,k in zip(streams,(TRAIN,BANK))]
        self.model = prepare(self.g,grid,paths,learning,calibration)
        if not self.model.receipt['optimizer']['success']:
            raise ArithmeticError('preliminary optimization did not converge')
        self.receipt = dict(self.model.receipt,seed=seed,mode=mode)

    def apply(self, y, batch=1024):
        y = np.asarray(y,dtype=float)
        if y.ndim != 2 or y.shape[0]!=self.g.n or not isinstance(batch,int) or batch<1:
            raise ValueError('expected retained observations by targets and a positive batch size')
        out = np.full((4,y.shape[1]),np.nan)
        for start in range(0,y.shape[1],batch):
            z = y[:,start:start+batch]
            ids = np.flatnonzero(supported(self.g,z))
            if not len(ids):
                continue
            unit = np.max(abs(z[:,ids]),axis=0)
            e,h,s = self.model.evaluate(z[:,ids]/unit)
            with np.errstate(over='ignore',invalid='ignore'):
                data = np.array([e,e-h,e+h,s])*unit
            valid = np.isfinite(data).all(axis=0)&(data[2]>data[1])&(data[3]>0)
            out[:,start+ids[valid]] = data[:,valid]
        return Interval(*out,np.isfinite(out[0]))
