"""Check linear paired projections, interpolated risks, Gaussian support and restored output."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import t

from checks import fixture,close
from folded_cal import Left,Segment,Calibration,LEVEL,Folded,train,METHODS
from physical import ROOT,digest,slow,line,pulse,Library,tail
from density import mesh
from interval import geometry
from research import freeze,Reused
from receipts import packed

FILES=['folded_check.py','folded_cal.py','minwidth.py','density.py','FOLDED.md','bands.py',
       'interval.py','physical.py','protection.py','optimizer.py','checks.py','research.py']


def direct(g,lib,cov,y):
    # Explicit normal equations for a small, well-conditioned fixture. This
    # independent path uses neither the profile residual map nor paired products.
    def fit(v):
        precision=np.linalg.inv(v)
        a=g.x.T@precision
        coefficients=np.linalg.solve(a@g.x,a)
        b=g.c@coefficients@y
        r=y-g.x@(coefficients@y)
        sd=np.sqrt(np.sum(r*(precision@r),axis=0)/g.d)
        se=sd*np.sqrt(g.c@np.linalg.solve(a@g.x,g.c))
        ll=-.5*(np.linalg.slogdet(v)[1]+np.linalg.slogdet(a@g.x)[1])-g.d*np.log(sd)
        return b,se,ll
    truth,scale,_=fit(cov)
    beta,se,logp=np.array([fit(g.cov(label)) for label in lib.labels]).transpose(1,0,2)
    w=np.exp(logp-logp.max(axis=0))
    w/=w.sum(axis=0)
    return ((beta*w).sum(axis=0)-truth)/scale,w*se/scale


def verify():
    g=fixture()
    labels,_=mesh(g,'1.0')
    lib=Library(g,labels)
    rng=np.random.default_rng(4610094)
    z0,z1=rng.normal(size=(2,g.n,137))
    q=np.array([np.full(lib.j,g.student),rng.uniform(1.2,2.1,lib.j)])
    guard=Calibration(lib,q)
    errors=dict(contrast=0.,basis=0.,tail=0.,covariance=0.,bank=0.)
    prior=[]
    for k,(a,b) in enumerate([(slow(0.),slow(.6)),(line(0.,0.),line(.4,.267)),
                               (pulse(0.,0.),pulse(.3,1.035))]):
        left,right=g.cov(a),g.cov(b)
        base=Left(lib,left,z0)
        seg=Segment(base,right,z1)
        for frac in (0.,.001,.15,.273,.90,.999,1.):
            cov=(1.-frac)*left+frac*right
            generator=np.column_stack([np.sqrt(1.-frac)*np.linalg.cholesky(left),
                                       np.sqrt(frac)*np.linalg.cholesky(right)])
            y=generator@np.vstack([z0,z1])
            errors['covariance']=max(errors['covariance'],close(generator@generator.T,cov,1.e-12))
            delta,basis=seg.evaluate(frac)
            e,r=direct(g,lib,cov,y)
            errors['contrast']=max(errors['contrast'],close(delta,e,1.e-10))
            errors['basis']=max(errors['basis'],close(basis,r,1.e-10))
            guard.check([k,frac],delta,basis)
            prior.append((e,r))
    allowed=(z0.shape[1]+1)*LEVEL-1.
    largest=0.
    for delta,r in prior:
        for j in range(len(q)):
            h=(q[j]@r)*guard.scales[j]
            risk=t.cdf(delta-h,g.d)+t.sf(delta+h,g.d)
            largest=max(largest,float(risk.sum()))
            assert risk.sum()<=allowed+1.e-9
            errors['tail']=max(errors['tail'],close(tail(g.d,delta,h),risk,1.e-11))
    # A small complete training, calibration and save/load cycle on untouched draws.
    prep=train(g,[4610093,0])
    data=rng.normal(size=(g.n,91))
    assert prep['optimizer'][1]['success']
    for j,key in enumerate(METHODS):
        if not prep['optimizer'][j]['success']:
            try:
                Folded(g,prep,key)
            except ArithmeticError:
                continue
            raise AssertionError('nonconverged preparation was accepted')
        model=Folded(g,prep,key)
        rec=json.loads(packed(freeze(model,'folded_'+key,.286,1.016)))
        restored=Reused(g,rec)
        a,b=model.apply(data),restored.apply(data,batch=23)
        assert a.delivered.all() and b.delivered.all()
        for field in ('estimate','diagnostic_se','lower','upper'):
            errors['bank']=max(errors['bank'],close(getattr(a,field),getattr(b,field),1.e-10))
    try:
        Folded(geometry(g.x,-g.c,g.spec['lengths'],g.spec['rows'],g.tr),prep)
    except ValueError:
        pass
    else:
        raise AssertionError('changed design accepted')
    return dict(errors=errors,queries=guard.count,columns=z0.shape[1],largest_tail_sum=largest,
                bound=allowed,nodes=prep['guard']['nodes'],optimizer=prep['optimizer'],
                sources={f:digest(ROOT/f) for f in FILES})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable checks')
    out=verify()
    print(out['errors'],out['nodes'])
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
