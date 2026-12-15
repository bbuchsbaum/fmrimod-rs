"""Experimental single-contrast intervals over continuous amplitude and frequency bands."""
from time import perf_counter
from hashlib import sha256
import json

import numpy as np
from scipy.linalg import eigvalsh

from physical import Library, Training, line, pulse, slow, multiplier, tail
from interval import Prepared, geometry, specification
from optimizer import constrain
from protection import cells, Protected

MARGIN = .002
LEVEL = .05-2*MARGIN
B = 1024
GRID = {'breathing': (line, .40, 12., .6, .0125, .05, (.12,.25,.40)),
        'pulse': (pulse, .30, 18., .5, .025, .075, (.15,.30))}


def latent(g,name):
    _,w,tau,b,*_ = GRID[name]
    eta=(1.-w)*b/w
    s=np.exp(-g.time/tau)*g.same
    a=s+eta*np.eye(g.n)
    rows=np.asarray(g.spec['rows'])
    phase=2*np.pi*g.tr*(rows[:,None]-rows)
    d=eigvalsh(1j*phase*s,a)
    e=eigvalsh(-phase**2*s,a)
    k=np.sqrt(2.*(d@d)**2+2.*np.sum(d**4)+e@e)
    if not np.isfinite(k) or k<=0:
        raise ValueError('no resolved frequency curvature')
    return float(k)


def folded(tr,low,high):
    """Image of a frequency interval under sampled cosine aliasing."""
    if not (0<tr and 0<=low<=high and np.isfinite([tr,low,high]).all()):
        raise ValueError('invalid band')
    fs=1./tr
    if high-low>=fs:
        return 0.,fs/2
    def fold(f):
        return abs(f-round(f/fs)*fs)
    edges=[fold(low),fold(high)]
    # Include turning points, which alternate between zero and the Nyquist frequency.
    for j in range(int(np.ceil(2*tr*low)),int(np.floor(2*tr*high))+1):
        edges.append((j%2)*fs/2)
    return min(edges),max(edges)


def partition(tr,center,width,k):
    lo,hi=folded(tr,center-width,center+width)
    step=np.sqrt(8*MARGIN*(1.-1.e-6)/(k*np.sqrt(.05*.95)))
    count=max(1,int(np.ceil((hi-lo)/step)))
    points=np.linspace(lo,hi,count+1)
    spent=np.sqrt(.05*.95)*k*np.max(np.diff(points))**2/8
    assert spent<MARGIN
    return points,float(spent)


def basis(breath,heart):
    if not (.12<=breath<=.45 and .65<=heart<=1.8):
        raise ValueError('ineligible frequency')
    grid,_=specification('no_lines')
    plans={}
    for name,center in [('breathing',breath),('pulse',heart)]:
        build,_,_,_,step,span,amplitudes=GRID[name]
        points=np.linspace(-span,span,2*round(span/step)+1)+center
        grid.append(build(0.,0.))
        for f in points:
            grid.extend(build(w,float(f)) for w in amplitudes)
        plans[name]=dict(center=center,fit=points.tolist())
    return grid,plans


class Guard:
    """Accumulate required radii. Save every frequency's worst subdivision and a digest."""

    def __init__(self,lib,critical,z):
        self.lib=lib
        self.critical=critical
        self.z=z
        self.count=0
        self.accept=(z.shape[1]+1)*LEVEL-1.
        if self.accept<=0:
            raise ValueError('insufficient calibration bank')
        self.worst=1.
        self.binding=None
        self.digest=sha256()
        self.maximum_margin=0.

    def check(self,v,key):
        d,r=self.lib.directions(v,self.z)
        h=self.critical@r
        df=self.lib.geom.d
        if not np.isfinite(h).all() or not (h>0).all() or not np.isfinite(d).all():
            raise ArithmeticError('nonfinite conditional pivot')
        initial=tail(df,d,h).sum()
        factor=1. if initial<=self.accept-1.e-10 else multiplier(df,d,h,LEVEL)
        assert tail(df,d,h*factor).sum()<=self.accept
        self.count+=1
        self.digest.update(json.dumps([key,initial,factor],allow_nan=False).encode())
        if factor>self.worst:
            self.worst=factor
            self.binding=key
        return float(factor)

    def track(self,left,right,name,f):
        parts=cells(left,right,MARGIN)
        max_bound=max(a[2] for a in parts)*np.sqrt(.05*.95)/8
        self.maximum_margin=max(self.maximum_margin,float(max_bound))
        assert max_bound<MARGIN
        worst=1.
        # Each zero-amplitude endpoint is in the fitting grid. Include
        # every right endpoint, with a fresh check for an unlisted line.
        for _,t,_,_ in parts:
            factor=self.check((1.-t)*left+t*right,[name,f,t])
            worst=max(worst,factor)
        return [f,len(parts),worst]

    def snapshot(self):
        return dict(nodes=self.count,multiplier=self.worst,binding=self.binding,
                    amplitude_margin=self.maximum_margin,anchors_sha256=self.digest.hexdigest())


class FrequencyBands(Prepared):
    """The default apply method delivers the broadest of the three nested intervals."""

    def __init__(self,g,seed,breath=.286,heart=1.016,progress=None):
        start=perf_counter()
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        g=self.g
        grid,plans=basis(breath,heart)
        lib=Library(g,grid)
        streams=np.random.SeedSequence(seed).spawn(2)
        learn,cal=[np.random.default_rng(st).normal(size=(g.n,n)) for st,n in zip(streams,(1536,B))]
        train=Training(lib,grid,learn)
        critical,diag=constrain(train,goal=LEVEL-.0005)
        if not diag['success'] or not np.isfinite(critical).all() or (critical<=0).any():
            raise ArithmeticError('preliminary widths failed')
        factors=train.factors()
        guard=Guard(lib,critical,cal)
        for j,shape in enumerate(grid):
            guard.check(g.cov(shape),['fitting',j])
        drift=guard.track(g.cov(slow(0.)),g.cov(slow(.6)),'drift',0.)
        for name,plan in plans.items():
            plan['latent']=latent(g,name)
        summary={}
        for level in ['discrete','typical','wide']:
            for name,plan in plans.items():
                fun,w,_,_,inner,outer,_=GRID[name]
                if level=='discrete':
                    fs,spent=plan['fit'],0.
                else:
                    fs,spent=partition(g.tr,plan['center'],inner if level=='typical' else outer,plan['latent'])
                tracks=[]
                left=g.cov(fun(0.,0.))
                for i,f in enumerate(fs):
                    tracks.append(guard.track(left,g.cov(fun(w,float(f))),name,float(f)))
                    if progress and ((i+1)%40==0 or i+1==len(fs)):
                        progress(level,name,i+1,len(fs),guard.count)
                plan[level]=dict(frequency_margin=spent,tracks=tracks)
            summary[level]=dict(guard.snapshot(),seconds=perf_counter()-start)
        self.receipt=dict(seed=seed,grid=grid,plans=plans,drift=drift,levels=summary,
                          training=1536,calibration=B,critical=critical.tolist(),
                          factors=factors.tolist(),optimizer=diag)
        self.model=Protected(lib,critical,guard.worst,factors,self.receipt)
