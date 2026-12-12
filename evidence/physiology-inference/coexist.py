"""Continuous additive covariance ratios. See JOINT.md before changing any range."""
from itertools import product
from time import perf_counter

import numpy as np
from scipy.linalg import eigvalsh

from bands import B,LEVEL,Guard
from interval import Prepared,geometry,specification
from physical import Library,Training,line,slow,pulse
from protection import Protected
from optimizer import constrain

MAXIMA=(.25,.50,.35)
ALLOWANCE=(.05-LEVEL)/3.


def combined(u,v,w,breath=.286,heart=1.016):
    scale=1.+u+v+w
    return ('sum',(.6/scale,0.,0.),(.4/scale,4.,0.),(u/scale,50.,0.),
            (v/scale,12.,breath),(w/scale,18.,heart))


def grid_and_paths():
    grid,paths=specification('fixed')
    for u,v,w in product(*[(0.,a/2,a) for a in MAXIMA]):
        if u+v+w>0.:
            grid.append(combined(u,v,w))
    assert len(grid)==47
    return grid,paths


def partition(base,extra,limit):
    lam=eigvalsh(extra,base)
    if not np.isfinite(lam).all() or lam[0]<=0 or not 0.<limit<=1.:
        raise ValueError('invalid additive covariance path')
    points=[0.]
    margins=[]
    while points[-1]<limit:
        z=lam/(1.+points[-1]*lam)
        k=np.sqrt(.5*(z@z)**2+np.sum(z**4))
        step=np.sqrt(8.*ALLOWANCE*(1.-1.e-6)/np.sqrt(.05*.95)/k)
        nxt=min(limit,points[-1]+step)
        spent=(nxt-points[-1])**2*k*np.sqrt(.05*.95)/8
        if not 0.<spent<ALLOWANCE or step<1.e-10 or len(points)>20000:
            raise ArithmeticError('unresolved additive curvature')
        points.append(float(nxt))
        margins.append(float(spent))
    return dict(points=points,margins=margins)


def box(g):
    base=g.cov(line(0.,0.))
    axes=[g.cov(slow(1.)),g.cov(line(1.,.286)),g.cov(pulse(1.,1.016))]
    parts=[partition(base,a,m) for a,m in zip(axes,MAXIMA)]
    return base,axes,parts


class Simultaneous(Prepared):
    """Model plus calibration for one predeclared sum of covariance components."""

    def __init__(self,g,seed,progress=None):
        start=perf_counter()
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        g=self.g
        fitted,paths=grid_and_paths()
        lib=Library(g,fitted)
        children=np.random.SeedSequence(seed).spawn(2)
        learn,cal=[np.random.default_rng(s).normal(size=(g.n,k)) for s,k in zip(children,(1536,B))]
        train=Training(lib,fitted,learn)
        critical,diag=constrain(train,goal=LEVEL-.0005)
        if not diag['success'] or not np.isfinite(critical).all() or (critical<=0.).any():
            raise ArithmeticError('preliminary width fit failed')
        factors=train.factors()
        guard=Guard(lib,critical,cal)
        for j,shape in enumerate(fitted):
            guard.check(g.cov(shape),['fit',j])
        for name,left,right in paths:
            guard.track(g.cov(left),g.cov(right),name,0.)
        lattice=dict(guard.snapshot(),seconds=perf_counter()-start)
        base,axes,parts=box(g)
        ticks=[p['points'] for p in parts]
        for i,u in enumerate(ticks[0]):
            drift=base+u*axes[0]
            for v in ticks[1]:
                background=drift+v*axes[1]
                for w in ticks[2]:
                    guard.check((background+w*axes[2])/(1.+u+v+w),['box',u,v,w])
            if progress:
                progress(i+1,len(ticks[0]),guard.count)
        full=dict(guard.snapshot(),seconds=perf_counter()-start)
        self.receipt=dict(seed=seed,grid=fitted,training=1536,calibration=B,optimizer=diag,
                          critical=critical.tolist(),factors=factors.tolist(),lattice=lattice,
                          continuous=full,parts=parts)
        self.model=Protected(lib,critical,guard.worst,factors,self.receipt)
