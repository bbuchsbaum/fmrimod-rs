"""Inversion of an actual randomized design under a sharp additive model.

This compares assignments on the same intact series. Do not shift a fixed
stimulus post hoc, permute temporally correlated scans, or infer randomization
from the presence of labels. The first column is the realized predictor.
All remaining columns are iid draws from its assignment law or the remainder
of a complete, uniform enumeration. Nuisance projection must be invariant
to assignment. The null-adjusted outcome is y - b * actual_predictor.
"""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

from diagnose import digest


def invert(nuisance,assignments,y):
    if assignments.shape[1]<20:
        raise ValueError('at least 20 assignments for a finite 5% rank threshold')
    if not all(np.isfinite(a).all() for a in [nuisance,assignments,y]):
        raise ValueError('nonfinite randomization inputs')
    if np.linalg.matrix_rank(nuisance)!=nuisance.shape[1]:
        raise ValueError('rank deficient nuisance basis')
    q=np.linalg.qr(nuisance)[0]
    x=assignments-q@(q.T@assignments)
    length=np.linalg.norm(x,axis=0)
    if np.any(length<=1.e-10*np.linalg.norm(assignments,axis=0)):
        raise ValueError('unidentifiable assignment')
    u=x/length
    a=length[0]
    y=y-q@(q.T@y)
    h=u[:,0]@y/a
    e=u[:,1:].T@(y-x[:,0,None]*h)
    # a ± u_j' x_0 = (a/2)||u_0 ± u_j||², using unit vectors.
    plus=(a/2)*np.sum((u[:,[0]]+u[:,1:])**2,axis=0)
    minus=(a/2)*np.sum((u[:,[0]]-u[:,1:])**2,axis=0)
    ties=np.minimum(plus,minus)<1.e-12*a
    r1=np.full_like(e,-np.inf)
    r2=np.full_like(e,np.inf)
    r1[~ties]=-e[~ties]/plus[~ties,None]
    r2[~ties]=e[~ties]/minus[~ties,None]
    k=assignments.shape[1]//20
    # Acceptance iff at least k competitors match or exceed the
    # absolute statistic. Their closed intervals all contain h.
    lower=h-np.partition(np.maximum(r1,r2),-k,axis=0)[-k]
    upper=h-np.partition(np.minimum(r1,r2),k-1,axis=0)[k-1]
    return h,lower,upper,int(ties.sum())


def reference():
    # Exhaust all balanced pair labels, with deterministic, arbitrary baseline
    # trajectories common to every possible assignment. No Gaussian assumption.
    rng=np.random.default_rng(3512012)
    n=48
    p=7
    t=np.arange(n)
    nuisance=np.column_stack([np.ones(n),t,t**2])
    patterns=rng.normal(size=(n,p)).cumsum(axis=0)
    labels=np.array(list(product((-1.,1.),repeat=p))).T
    x=patterns@labels
    y=np.column_stack((np.sin(.13*t),rng.standard_t(3,n),t%3,np.exp(-t/12),
                       rng.normal(size=n).cumsum()))
    q=np.linalg.qr(nuisance)[0]
    w=x-q@(q.T@x)
    w/=np.linalg.norm(w,axis=0)
    accepted=[]
    checks=0
    for i in range(x.shape[1]):
        actual=y+1.7*x[:,[i]]
        cases=np.roll(x,-i,axis=1)
        h,lo,hi,ties=invert(nuisance,cases,actual)
        assert ties==1 and np.all((lo<=h)&(h<=hi))
        accepted.append((lo<=1.7)&(1.7<=hi))
        for b in np.linspace(-1.,4.,41):
            # Direct rank count. Include the realized assignment and any ties.
            signal=actual-b*x[:,[i]]
            scores=np.abs(w.T@signal)
            pval=(scores>=scores[i]-1.e-10).mean(axis=0)
            np.testing.assert_array_equal((b>=lo)&(b<=hi),pval>.05)
            checks+=y.shape[1]
        h1,l1,u1,_=invert(nuisance,cases,actual-2.*x[:,[i]])
        np.testing.assert_allclose([h1,l1,u1],np.array([h,lo,hi])-2,atol=1.e-10,rtol=1.e-10)
    rates=np.mean(accepted,axis=0)
    assert np.all(rates>=.95)
    _,lo,hi,ties=invert(nuisance,np.tile(x[:,[0]],(1,20)),y)
    assert ties==19 and np.isneginf(lo).all() and np.isposinf(hi).all()
    return dict(script=digest(Path(__file__)),assignments=x.shape[1],rank_decisions=checks,
                coverage=rates.tolist(),all_ties_unbounded=True)


if __name__=='__main__':
    result=reference()
    print(result)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
