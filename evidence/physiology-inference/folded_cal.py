"""Continuous-band calibration using paired Gaussian endpoints. See FOLDED.md."""
from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.special import softmax

from bands import GRID,folded,latent
from density import mesh
from interval import geometry,Prepared
from physical import Library,Training,Fit,slow,multiplier,tail
from minwidth import minimize_worst
from optimizer import constrain
from protection import cells,Protected
from receipts import packed,design_info

MARGIN=.001
LEVEL=.05-2*MARGIN
COUNT=2048
METHODS=['mean','balanced']
CENTERS={'breathing':.286,'pulse':1.016}


def frequencies(g,name):
    k=latent(g,name)
    center=CENTERS[name]
    width=GRID[name][5]
    low,high=folded(g.tr,center-width,center+width)
    dx=np.sqrt(8.*MARGIN*(1.-1.e-6)/(k*np.sqrt(.05*.95)))
    fs=np.linspace(low,high,1+max(1,int(np.ceil((high-low)/dx))))
    allowance=k*max(np.diff(fs))**2*np.sqrt(.05*.95)/8
    if not 0<=allowance<MARGIN:
        raise ArithmeticError('invalid frequency subdivision')
    return fs,dict(center=center,latent=k,margin=float(allowance),lo=low,hi=high)


class Left:
    """Hold the background projections while the oscillator frequency varies."""

    def __init__(self,lib,cov,z):
        self.lib=lib
        self.cov=cov
        self.y=np.linalg.cholesky(cov)@z
        self.estimate=lib.coef@self.y
        self.ss=np.empty_like(self.estimate)
        # Limit the optional cache. The fallback only costs an extra projection.
        self.cache=[] if lib.j*self.y.nbytes<=320*(1<<20) else None
        for i,fit in enumerate(lib.fits):
            residual=fit.proj@self.y
            if self.cache is not None:
                self.cache.append(residual)
            self.ss[i]=np.einsum('ij,ij->j',residual,residual)


class Segment:
    """All fitting shapes are fixed along an affine covariance path."""

    def __init__(self,left,cov,z):
        self.left=left
        self.cov=cov
        self.y=np.linalg.cholesky(cov)@z
        lib=left.lib
        self.estimate=lib.coef@self.y
        self.ss=np.empty_like(self.estimate)
        self.cross=np.empty_like(self.estimate)
        for i,fit in enumerate(lib.fits):
            x=left.cache[i] if left.cache is not None else fit.proj@left.y
            y=fit.proj@self.y
            self.ss[i]=np.einsum('ij,ij->j',y,y)
            self.cross[i]=np.einsum('ij,ij->j',x,y)

    def evaluate(self,t):
        low,high=np.sqrt(1.-t),np.sqrt(t)
        lib=self.left.lib
        estimate=low*self.left.estimate+high*self.estimate
        residual=(1.-t)*self.left.ss+t*self.ss+(2.*low*high)*self.cross
        if not (residual>0.).all():
            raise ArithmeticError('nonpositive residual energy')
        scale=np.sqrt(residual/lib.geom.d)
        score=-.5*lib.offset[:,None]-lib.geom.d*np.log(scale)
        weight=softmax(score,axis=0)
        center=(weight*estimate).sum(axis=0)
        basis=weight*scale*lib.units[:,None]
        v=(1.-t)*self.left.cov+t*self.cov
        ref,se=Fit(lib.geom,v).evaluate(low*self.left.y+high*self.y)
        return (center-ref)/se,basis/se


class Calibration:
    def __init__(self,lib,coefficients):
        self.lib=lib
        self.q=np.asarray(coefficients)
        self.count=0
        self.margin=0.
        self.binding=[None]*len(self.q)
        self.scales=np.ones(len(self.q))
        self.digest=sha256()

    def check(self,key,shift,ratios):
        half=self.q@ratios
        if not (np.isfinite(half).all() and np.isfinite(shift).all() and (half>0.).all()):
            raise ArithmeticError('invalid conditional interval')
        n=len(shift)
        target=LEVEL*(n+1)-1.
        if target<=0:
            raise ValueError('insufficient calibration samples')
        df=self.lib.geom.d
        current=tail(df,shift,half*self.scales[:,None]).sum(axis=1)
        for j in np.flatnonzero(current>target-1.e-10):
            bound=multiplier(df,shift,half[j],LEVEL)
            if bound>self.scales[j]:
                self.scales[j]=bound
                self.binding[j]=key
            assert tail(df,shift,self.scales[j]*half[j]).sum()<=target
        self.count+=1
        self.digest.update(packed([key,current.tolist(),self.scales.tolist()]))

    def track(self,left,cov,z,kind,frequency):
        seg=Segment(left,cov,z)
        parts=cells(left.cov,cov,MARGIN)
        maximum=max(p[2] for p in parts)*np.sqrt(.05*.95)/8.
        assert maximum<MARGIN
        self.margin=max(self.margin,float(maximum))
        # Every left endpoint is in the fitting grid and is checked separately.
        for _,t,_,_ in parts:
            self.check([kind,frequency,t],*seg.evaluate(t))
        return [frequency,len(parts),float(maximum)]


def calibrate(lib,coefficients,z0,z1,progress=None):
    guard=Calibration(lib,coefficients)
    g=lib.geom
    for j,label in enumerate(lib.labels):
        guard.check(['fit',j],*lib.directions(label,z0))
    for label in [slow(0.),GRID['breathing'][0](0.,0.),GRID['pulse'][0](0.,0.)]:
        assert label in lib.labels
    drift=guard.track(Left(lib,g.cov(slow(0.)),z0),g.cov(slow(.6)),z1,'drift',0.)
    plans={}
    for name in CENTERS:
        build,top=GRID[name][:2]
        fs,info=frequencies(g,name)
        background=Left(lib,g.cov(build(0.,0.)),z0)
        tracks=[]
        for i,f in enumerate(fs):
            tracks.append(guard.track(background,g.cov(build(top,float(f))),z1,name,float(f)))
            if progress and ((i+1)%30==0 or i+1==len(fs)):
                progress(name,i+1,len(fs),guard.count)
        del background
        plans[name]=dict(info,tracks=tracks)
    return dict(drift=drift,plans=plans,largest_amplitude_allowance=guard.margin,
                scales=guard.scales.tolist(),binding=guard.binding,nodes=guard.count,
                anchors_sha256=guard.digest.hexdigest(),level=LEVEL)


def train(g,seed,progress=None):
    if not __debug__:
        raise RuntimeError('enable numerical assertions')
    start=perf_counter()
    g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
    labels,extra=mesh(g,'1.0')
    lib=Library(g,labels)
    learn,z0,z1=[np.random.default_rng(child).normal(size=(g.n,COUNT))
                 for child in np.random.SeedSequence(seed).spawn(3)]
    fit=Training(lib,labels+extra,learn)
    factors=fit.factors()
    predictions=[constrain(fit,goal=LEVEL-.0005),minimize_worst(fit,LEVEL-.0005,limit=500)]
    coefficients=np.array([q for q,_ in predictions])
    diagnostics=[info for _,info in predictions]
    if not np.isfinite(coefficients).all() or (coefficients<=0.).any():
        raise ArithmeticError('invalid training coefficients')
    interim=perf_counter()
    if progress:
        progress('optimizer',diagnostics)
    del fit,learn
    # Record a finite nonconverged rule for diagnosis. Its bank is ineligible.
    guard=calibrate(lib,coefficients,z0,z1,progress)
    return dict(design=design_info(g),grid=labels,extra=extra,seed=seed,training=COUNT,calibration=COUNT,
                optimizer=diagnostics,critical=coefficients.tolist(),factors=factors.tolist(),
                guard=guard,train_seconds=interim-start,seconds=perf_counter()-start)


class Folded(Prepared):
    """Use one preselected rule. Never select among banks using outcome data."""

    def __init__(self,g,receipt,rule='balanced'):
        j=METHODS.index(rule)
        if not receipt['optimizer'][j]['success']:
            raise ArithmeticError('training did not converge')
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        if design_info(self.g)!=receipt['design']:
            raise ValueError('different preparation design')
        self.receipt=receipt
        self.model=Protected(Library(self.g,receipt['grid']),np.array(receipt['critical'][j]),
                             receipt['guard']['scales'][j],np.array(receipt['factors']),receipt)
