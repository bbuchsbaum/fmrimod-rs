"""Independent refinement of power bounds for a particular slow-task alternative."""
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import hyp1f1, roots_legendre
from scipy.stats import t, nct, ncf, beta, chi2, norm

from bound import geometry,verify,log_ratio
from physical import ROOT,digest,fixed,slow

SHIFT=2.8
K0=3.82
K1=3.86
L=.023


def greater(coef,order):
    # P(sum c_j Z_j^2 > 0) by characteristic-function inversion.
    coef=np.asarray(coef)
    if np.min(coef)>=0.:
        return float(np.max(coef)>0)
    if np.max(coef)<=0.:
        return 0.
    roots,weights=nodes(order)
    x=roots[:,None]*coef/np.linalg.norm(coef)
    angle=.5*np.arctan(x).sum(axis=1)
    mod=np.exp(-.25*np.log1p(x*x).sum(axis=1))
    result=.5+weights@(np.sin(angle)*mod)
    assert -1.e-10<=result<=1.+1.e-10
    return float(result)


@lru_cache(None)
def nodes(n):
    x,w=roots_legendre(n)
    s=.5*(x+1.)
    # Square the odds so a single dominant eigenvalue is resolved at large x.
    return (s/(1.-s))**2,w/(np.pi*s*(1.-s))


def alt_density(n,direction2):
    return np.exp(-SHIFT**2/2)*hyp1f1(n/2,.5,.5*SHIFT**2*direction2)


def expectation(p,outer,inner,stop,step):
    # Conditional positive part with the cross term removed and
    # exponent d/2. Only this control has that approximation.
    n=len(p)
    d=n-1
    e=np.linalg.eigvalsh(p[1:,1:])
    def term(z):
        s=z*z/(d+z*z)
        f=alt_density(n,s)
        a=s*p[0,0]+(1.-s)*e
        h=(K0/f)**(2./n)
        prob=greater(a-h,inner)
        tilt=greater(1.-h/a,inner)
        value=prob-np.exp(.5*np.log(h/a).sum())*tilt
        if not -1.e-9<=value<=1.+1.e-9:
            raise ArithmeticError(value)
        return 2.*f*value*t.pdf(z,d)
    total=0.
    roots,weights=roots_legendre(outer)
    for left in np.arange(0.,stop,step):
        points=left+.5*step*(1.+roots)
        total+=.5*step*(weights@np.array([term(x) for x in points]))
    return float(total)


def normalized_precision(chol):
    w=solve_triangular(chol,np.eye(len(chol)),lower=True)
    return (w.T@w)*np.exp(2*np.log(np.diag(chol)).mean())


def values(a,b,stream,n,component,check=False):
    # Each coupled pair changes the sign of the first coordinate, with
    # no symmetry assumption on the rejection rule beyond POWER.md.
    dim=len(a)
    z=stream.normal(size=(dim,n))
    if component=='effect':
        z[0]+=SHIFT
    elif component=='lower':
        z=b@z
    else:
        raise ValueError(component)
    r2=np.einsum('ij,ij->j',z,z)
    s=z[0]**2/r2
    lf=np.log(alt_density(dim,s))
    def likelihood(chol):
        p=normalized_precision(chol)
        cross=2.*z[0]*(p[0,1:]@z[1:])/r2
        base=(p[0,0]*z[0]**2+np.einsum('ij,ij->j',z[1:],p[1:,1:]@z[1:]))/r2
        return base,-(dim/2)*np.log(np.array([base+cross,base-cross]))
    base,lg=likelihood(a)
    _,lh=likelihood(b)
    if check:
        for k,arr in enumerate([z,z*np.r_[-1.,np.ones(dim-1)][:,None]]):
            for chol,logs in [(a,lg),(b,lh)]:
                marginal,alternative=log_ratio(arr,chol,SHIFT)
                np.testing.assert_allclose(marginal,logs[k],rtol=0.,atol=1.e-10)
                np.testing.assert_allclose(alternative,lf,rtol=0.,atol=1.e-10)
    def pay(logs):
        return -np.expm1(np.minimum(0.,logs))
    new=pay(np.log(K1)+lg-np.logaddexp(lf,np.log(L)+lh))
    if component=='lower':
        # Distribution under h is not symmetric in this coordinate.
        return new[:1]
    old=pay(np.log(K0)+lg-lf)
    ctrl=pay(((dim-1)/dim)*(np.log(K0)-lf-(dim/2)*np.log(base)))
    return np.array([old.mean(axis=0)-ctrl,new.mean(axis=0)-ctrl])


def checks(p):
    d=len(p)-1
    beta_errors=[]
    for count in [1,4,20,77,145]:
        for x in [.001,.02,.1,.5,.87,.98]:
            coeff=np.r_[np.full(count,1.-x),np.full(d-count,-x)]
            ref=beta.sf(x,count/2,(d-count)/2)
            beta_errors.append(abs(greater(coeff,320)-ref))
    assert max(beta_errors)<1.e-9,max(beta_errors)
    # A squared noncentral Student has a noncentral F law. The two
    # separate Student PDFs can lose precision in the negative tail.
    points=np.linspace(0.,8.,201)[1:]
    ratio=alt_density(d+1,points**2/(d+points**2))
    direct=np.max(abs(nct.pdf(points,d,SHIFT)+nct.pdf(-points,d,SHIFT)-2*t.pdf(points,d)*ratio))
    error=np.max(abs(2*points*ncf.pdf(points**2,1,d,SHIFT**2)-2*t.pdf(points,d)*ratio))
    assert error<1.e-10,error
    # For identity precision, J depends on s alone. Compare a
    # direct adaptive integral of J using the noncentral t density.
    from scipy.integrate import quad
    def identity(x):
        f=alt_density(d+1,x*x/(d+x*x))
        return max(1.-(K0/f)**(d/(d+1)),0.)*2*t.pdf(x,d)*f
    identity_ref=quad(identity,0.,16.,epsabs=1.e-12,epsrel=1.e-12)[0]
    # Split at the known kink to avoid relying on smoothness there.
    from scipy.optimize import brentq
    cut=brentq(lambda x:alt_density(d+1,x*x/(d+x*x))-K0,0.,10.)
    x,w=roots_legendre(64)
    z=cut+(16.-cut)*.5*(1.+x)
    f=alt_density(d+1,z**2/(d+z*z))
    via_tilt=.5*(16.-cut)*np.dot(w,(1.-(K0/f)**(d/(d+1)))*
                                   (2*z*ncf.pdf(z*z,1,d,SHIFT**2)))
    assert abs(identity_ref-via_tilt)<1.e-10
    bound=chi2.cdf(d*.4,d)+norm.sf(16*np.sqrt(.4)-SHIFT)+norm.sf(16*np.sqrt(.4)+SHIFT)
    assert bound<1.e-9
    settings=[(24,160,16.,2.),(32,224,16.,1.),(48,320,16.,1.)]
    control=[expectation(p,*opts) for opts in settings]
    assert np.ptp(control)<1.e-9
    return dict(beta_error=float(max(beta_errors)),tilt_error=float(error),student_pdf_discrepancy=float(direct),
                identity_error=float(abs(identity_ref-via_tilt)),
                omitted_mass=float(bound),quadrature=settings,control=control)


def run(a,b,j,blocks):
    seed=[4620080,j]
    component=['effect','lower'][j]
    rng=np.random.default_rng(seed)
    size=8192
    total=np.zeros(2-j)
    squares=total.copy()
    for block in range(blocks):
        value=values(a,b,rng,size,component,check=block==0)
        assert np.isfinite(value).all() and value.min()>=(-1. if j==0 else 0.) and value.max()<=1.
        total+=value.sum(axis=1)
        squares+=np.einsum('ij,ij->i',value,value)
        if (block+1)%256==0:
            print(component,block+1,'of',blocks,flush=True)
    n=size*blocks
    width=2-j
    risk=np.log(6000.)
    variance=squares/n+np.sqrt(risk/(2*n))
    margin=np.sqrt(2*variance*risk/n)+2.*width*risk/(3.*n)
    return dict(seed=seed,draws=n,mean=(total/n).tolist(),mean_square=(squares/n).tolist(),
                second_moment_upper=variance.tolist(),margin=margin.tolist())


def study():
    g=fixed('white')
    alt=g.cov('long')
    upper=g.cov(slow(.60))
    lower=g.cov(slow(.15))
    w,c=geometry(g,alt,upper)
    a=np.linalg.cholesky(c)
    b=np.linalg.cholesky(w@lower@w.T)
    tests=checks(normalized_precision(a))
    tests['upper']=verify(w,g,alt,upper,a,SHIFT)
    tests['lower']=verify(w,g,alt,lower,b,SHIFT)
    ctrl=tests['control'][-1]
    print('checks passed',tests,flush=True)
    f=run(a,b,0,4096)
    h=run(a,b,1,512)
    target=float(nct.sf(g.student,g.d,SHIFT)+nct.cdf(-g.student,g.d,SHIFT)-.10)
    np.testing.assert_allclose(target,ncf.sf(g.student**2,1,g.d,SHIFT**2)-.10,rtol=0.,atol=1.e-12)
    rows=[]
    for j,(k,l) in enumerate([(K0,0.),(K1,L)]):
        estimate=.05*k-.03*l+ctrl+f['mean'][j]+l*h['mean'][0]
        margin=f['margin'][j]+l*h['margin'][0]
        limit=estimate+margin+1.e-8
        rows.append(dict(k=k,l=l,estimate=estimate,margin=margin,upper=limit,excluded=limit<target))
    files=['refine.py','bound.py','physical.py','PRECISION.md','POWER.md','FOCUS.md',
           '../ordinary-inference/designs.py','../ordinary-inference/broader.py','../afni-reml/calibrated/study.py']
    return dict(checks=tests,power_target=target,conditional_numerical_margin=1.e-8,
                effect=f,lower=h,bounds=rows,sources={k:digest(ROOT/k) for k in files})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    report=study()
    print(report['bounds'])
    with Path(sys.argv[1]).open('x') as stream:
        stream.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
