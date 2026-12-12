"""Test the frequency certificate against real two-channel derivatives and quadrature."""
from pathlib import Path
import sys
import json

import numpy as np
from scipy.linalg import eigvalsh
from numpy.polynomial.hermite_e import hermegauss
from itertools import product

from checks import fixture, close
from physical import ROOT, digest
from bands import GRID, latent, partition, folded, MARGIN, basis


def direct(v,d,e):
    p=np.linalg.solve(v,d)
    q=np.linalg.solve(v,e)
    return np.sqrt(.5*np.trace(p@p)**2+np.trace(p@p@p@p)+.5*np.trace(q@q))


def integrate():
    # Three dimensions with noncommuting derivatives. Differentiate the
    # Gaussian log density explicitly and integrate with exact quadrature.
    d=np.array([[.1,.23,.7],[.23,-.52,.03],[.7,.03,.24]])
    e=np.array([[.2,.22,.45],[.22,-.2,0.],[.45,0.,.37]])
    nodes,weights=hermegauss(7)
    integral=np.zeros(2)
    for ids in product(range(7),repeat=3):
        z=nodes[list(ids)]
        weight=np.prod(weights[list(ids)])/(2*np.pi)**1.5
        slope=(z@d@z-np.trace(d))/2
        second=(np.trace(d@d-e)+z@(e-2*d@d)@z)/2
        term=second+slope**2
        integral+=weight*np.array([term,term**2])
    return close(integral,[0.,direct(np.eye(3),d,e)**2],1.e-11)


def verify(g,name,center):
    fun,w,tau,b,inner,outer,_=GRID[name]
    k=latent(g,name)
    base=g.cov(fun(0.,0.))
    eta=(1-w)*b/w
    v=np.exp(-g.time/tau)*g.same
    phase=2*np.pi*g.tr*np.asarray(g.spec['rows'])
    omega=np.diag(phase)
    generator=np.block([[np.zeros_like(omega),-omega],[omega,np.zeros_like(omega)]])
    latent0=np.kron(np.eye(2),v+eta*np.eye(g.n))
    err=0.
    largest=0.
    cov_error=0.
    for f in [0.,center,center-inner,center+outer]:
        c,s=np.diag(np.cos(f*phase)),np.diag(np.sin(f*phase))
        rotation=np.block([[c,-s],[s,c]])
        full=rotation@latent0@rotation.T
        derivative=generator@full-full@generator
        second=generator@derivative-derivative@generator
        # Complex and real representations must give the same norm in Hz.
        err=max(err,close(k,direct(full,derivative,second),1.e-10))
        for a in [0.,w*.4,w*.9,w]:
            extra=(1.-a)*base-a*eta*np.eye(g.n)
            assert np.linalg.eigvalsh(extra)[0]>=-1.e-12
            obs=a*full[:g.n,:g.n]+extra
            cov_error=max(cov_error,close(obs,g.cov(fun(a,f)),1.e-12))
            actual=direct(obs,a*derivative[:g.n,:g.n],a*second[:g.n,:g.n])
            assert actual<=k*(1.+1.e-10)
            largest=max(largest,actual/k)
    for width in [inner,outer]:
        points,margin=partition(g.tr,center,width,k)
        assert margin<MARGIN
        assert abs(margin-np.max(np.diff(points))**2*k*np.sqrt(.05*.95)/8)<1.e-13
    return dict(latent=k,absolute_error=err,max_observed_ratio=largest,covariance_error=cov_error)


def alias_checks():
    n=0
    for tr in [.5,1.3,2.,3.]:
        for low,high in [(0.,1.7),(.236,.336),(.2735,.2985),(.941,1.091),(.991,1.041),(.1,.1),
                         (0.,.5/tr),(.5/tr,1./tr)]:
            a,b=folded(tr,low,high)
            freq=np.linspace(low,high,5001)
            # Invert the sampled cosine at one lag, independently of the folding rule.
            selected=np.arccos(np.cos(2*np.pi*tr*freq))/(2*np.pi*tr)
            allowance=(high-low)/5000+1.e-8
            assert a-1.e-8<=selected.min()<=a+allowance
            assert b-allowance<=selected.max()<=b+1.e-8
            n+=1
    return n


if __name__=='__main__':
    g=fixture()
    result=dict(hermite_error=integrate(),alias_checks=alias_checks(),
                sources={f:digest(ROOT/f) for f in ['bands.py','band_check.py','checks.py','BANDS.md']},
                respiratory=verify(g,'breathing',.286),heart=verify(g,'pulse',1.016))
    print(result['respiratory'],result['heart'])
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
