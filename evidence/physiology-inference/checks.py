"""Independent base R, analytic and adversarial checks. Run with assertions enabled."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from itertools import product
from hashlib import sha256

import numpy as np
import scipy
from scipy.linalg import eigvalsh
from scipy.special import stdtrit
from numpy.polynomial.hermite_e import hermegauss

from interval import geometry, Prepared, supported, specification
from physical import ROOT, Fit, slow, line, pulse, multiplier, digest, Library
from protection import cells, curvature, ALPHA, SLACK
from trajectories import task


def close(a,b,limit=2.e-9):
    a,b = np.asarray(a),np.asarray(b)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a,b,atol=limit,rtol=limit)
    return float(np.max(abs(a-b)))


def fixture():
    rows = np.setdiff1d(np.arange(44),[2,4,16,27,28,40])
    x = np.column_stack((rows<21,rows>=21,np.sin(.18*rows),np.cos(.49*rows)))
    c = np.array([.2,-.2,1.2,.35])
    return geometry(x,c,[21,23],rows,1.3)


def reference(g,model,y):
    # The independent language gets only the width coefficients and random
    # numbers. It reconstructs X, c, lags, every covariance and every fit.
    prep = model.receipt
    parts = ['fit','drift','breathing-0','cardiac-0']
    keys = [[parts.index(key[0]),key[1]] for key,_,_ in prep['anchors']]
    k = len(keys)
    rng = np.random.default_rng(np.random.SeedSequence(prep['seed']).spawn(2)[1])
    z = rng.normal(size=(g.n,2048))
    arrays = [prep['multipliers'],prep['scale'],prep['factors'],y,z,k,np.array(keys).T]
    data = b''.join(np.array(v,dtype='<f8').tobytes(order='F') for v in arrays)
    with tempfile.TemporaryDirectory() as td:
        src, dest = Path(td)/'inputs.bin', Path(td)/'results.bin'
        src.write_bytes(data)
        cmd = ['Rscript','--vanilla',ROOT/'dense.R',src,dest]
        out = subprocess.run(cmd,check=True,stdout=subprocess.PIPE,text=True)
        values = np.fromfile(dest,dtype='<f8')
        raw_hash = digest(dest)
    expected = np.array([g.cov(v) for v in prep['grid']])
    n = expected.size
    cov_error = close(expected, values[:n].reshape(expected.shape), 2.e-13)
    answer = np.array(model.model.evaluate(y))
    result_error = close(answer, values[n:n+answer.size].reshape(answer.shape))
    roots = values[n+answer.size:].reshape(k,3)
    risk_error = close([a[1] for a in prep['anchors']],roots[:,0],1.e-10)
    # A bracket of length <= 2^-27 times the initial bracket. R uses uniroot.
    root_error = close([a[2] for a in prep['anchors']],roots[:,1],3.e-8)
    safe = ((2048+1)*.0485-1)/2048
    assert max(roots[:,2]) <= safe+1.e-11
    return dict(version=out.stdout.strip(),input_sha256=sha256(data).hexdigest(),output_sha256=raw_hash,
                covariances=len(expected),anchors=k,targets=y.shape[1],covariance_error=cov_error,
                estimate_radius_se_error=result_error,risk_error=risk_error,root_error=root_error,
                max_final_risk=float(max(roots[:,2])),ceiling=safe)


def bounded(g):
    _, paths = specification('fixed')
    largest = 0.
    count = 0
    error = 0.
    for name, left, right in paths:
        a, b = g.cov(left),g.cov(right)
        last = 0.
        for start,stop,norm,scale in cells(a,b):
            assert start==last and stop>start
            last = stop
            lo,hi = (1-start)*a+start*b, scale*((1-stop)*a+stop*b)
            # Compute derivative directly from the physical matrices at
            # both ends and the midpoint, not through relative eigenvalues.
            bound = []
            for center in (lo,(lo+hi)/2,hi):
                d = np.linalg.solve(center,hi-lo)
                value = np.sqrt(.5*np.trace(d@d)**2+np.trace(d@d@d@d))
                bound.append(float(value))
            error = max(error,close(max(bound),norm,1.e-10))
            largest = max(largest,max(bound)*np.sqrt(.05*.95)/8)
            assert bound[1]<=max(bound[0],bound[2])+1.e-12
            count += 1
        assert last==1.
    assert largest < SLACK
    # Independently integrate Gaussian likelihood derivatives in three
    # dimensions. The squared normalized second derivative is degree eight.
    nodes,weights = hermegauss(7)
    v = np.array([-.25,.14,.3])
    moments = np.zeros(2)
    for ijk in product(range(7),repeat=3):
        z = nodes[list(ijk)]
        wt = np.prod(weights[list(ijk)])/((2*np.pi)**1.5)
        first = .5*v@(z*z-1.)
        second = (v*v)@(.5-z*z)
        value = first**2 + second
        moments += wt*np.array([value,value**2])
    target = .5*(v@v)**2+(v*v)@(v*v)
    gh_error = close(moments,[0.,target],1.e-12)
    return dict(cells=count,actual_maximum_margin=largest,curvature_error=error,
                gaussian_quadrature_error=gh_error)


def adversarial(g,model,y):
    a=model.apply(y)
    assert a.delivered.all()
    # Change every design coefficient, including a non-unit contrast,
    # rescale both signs and vary batch boundaries and feature order.
    t = np.array([.3,1.9,-2.,.14])
    err = 0.
    for scale in (3.2,-.7):
        changed = model.apply((scale*y + (g.x@t)[:,None])[:,::-1],batch=7)
        for left,right in [(a.estimate,changed.estimate),
                           (a.lower,changed.lower if scale>0 else changed.upper),
                           (a.upper,changed.upper if scale>0 else changed.lower)]:
            err=max(err,close(left*scale+g.c@t,right[::-1],1.e-10))
        err=max(err,close(abs(scale)*a.diagnostic_se,changed.diagnostic_se[::-1],1.e-10))
    invalid = np.column_stack((y[:,:2],g.x@t,np.zeros(g.n),y[:,1],y[:,0],y[:,2]))
    invalid[0,4]=np.nan
    invalid[-1,5]=np.inf
    chosen = model.apply(invalid,batch=3)
    np.testing.assert_array_equal(chosen.delivered,[True,True,False,False,False,False,True])
    close(chosen.estimate[[0,1,6]],a.estimate[:3])
    assert np.isnan(chosen.lower[2:6]).all()
    base = [g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr]
    tries=0
    for i,v in [(0,g.x[:,[0,0,2,3]]),(1,np.zeros(4)),(1,[1.,np.nan,0.,0.]),
                (2,[0,44]),(3,list(reversed(g.spec['rows']))),(3,[0]*g.n),(4,np.nan),(4,0.)]:
        try:
            geometry(*(base[:i]+[v]+base[i+1:]))
        except ValueError:
            tries+=1
        else:
            raise AssertionError('invalid geometry delivered a fit')
    for fn in [lambda:specification('fixed',np.nan,1.),lambda:specification('fixed',.1,1.),
               lambda:model.apply(y[:-1]),lambda:model.apply(y,batch=0),
               lambda:multiplier(g.d,np.zeros(18),np.ones(18))]:
        try: fn()
        except ValueError: tries+=1
        else: raise AssertionError('invalid input accepted')
    # With one identity shape the conditional correction reduces to an
    # explicit Student quantile, including the finite-bank rank margin.
    lib=Library(g,[(0.,0.)])
    z=np.random.default_rng(4610022).normal(size=(g.n,1000))
    shift,ratio=lib.directions(np.eye(g.n),z)
    close(shift,0.,1.e-12)
    close(ratio,1.,1.e-12)
    level=((1001*.0485)-1)/1000.
    exact=-stdtrit(g.d,level/2)
    actual=multiplier(g.d,shift,ratio[0],.0485)
    assert exact-1.e-12 <= actual <= exact+4.e-8
    # Explicit identity-noise closed form (two group means).
    xx=np.kron(np.eye(2),np.ones((4,1)))
    u=geometry(xx,[1,-1],[4,4],list(range(8)),2.)
    e,s=Fit(u,np.eye(8)).evaluate(np.array([2.,3.,4.,5.,-3.,-1.,1.,3.])[:,None])
    close(e,3.5); close(s,np.sqrt(25./12))
    # Preserve original lag across gaps. Sampling f and f + 1/TR agrees.
    close(g.cov(line(.25,.286)),g.cov(line(.25,.286+1/g.tr)),5.e-13)
    close(g.cov(slow(0.))[1,2],np.exp(-2*g.tr/3),1.e-12)
    assert np.all(g.cov(slow(.6))[~g.same]==0.)
    for name,old,match in [('white','long',slow(.4)),('respiratory','resp',line(.25,.286)),
                           ('cardiac','alias',pulse(.30,1.016))]:
        a=task(name)
        close(a.cov(old),a.cov(match),1.e-12)
    return dict(equivariance_error=err,known_root_error=float(actual-exact),rejected_inputs=tries,
                unavailable_slots=int((~chosen.delivered).sum()))


def run():
    g=fixture()
    y=np.random.default_rng(4610020).normal(size=(g.n,51))
    model=Prepared(g,[4610021,0])
    names=['dense.R','checks.py','interval.py','physical.py','optimizer.py','protection.py',
           'trajectories.py','../ordinary-inference/diagnose.py','../ordinary-inference/broader.py',
           '../afni-reml/reference.py','../ordinary-inference/designs.py','../afni-reml/calibrated/study.py']
    return dict(sources={n:digest(ROOT/n) for n in names},python=sys.version.split()[0],
                numpy=np.__version__,scipy=scipy.__version__,dense=reference(g,model,y),
                functions=adversarial(g,model,y),paths=bounded(g))


if __name__=='__main__':
    assert __debug__
    record = run()
    Path(sys.argv[1]).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(record['dense'],record['functions'],record['paths'])
