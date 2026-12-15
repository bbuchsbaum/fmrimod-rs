"""An upper bound on minimum attainable power over the declared pulse probes."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import hyp1f1,logsumexp
from scipy.stats import nct

from folded_study import NAMES,PERIODS,design,scenarios
from physical import ROOT,pulse,Fit,digest
from power_screen import SHIFT,LEVELS,transform
from test_power import known_identity
from bound import log_ratio
from research import signature,versions

ALTS=[2,9,10,11,12,15,16,*range(22,29),*range(37,45)]
TRAIN=32768
N=1048576
BLOCK=4096
SOURCE=['PULSE_POWER.md','POWER.md','pulse_power.py','bound.py','power_screen.py',
        'test_power.py','folded_study.py','alignment.py','band_study.py',
        'trajectories.py','panel.py','../ordinary-inference/designs.py',
        '../afni-reml/calibrated/study.py']


def shapes(index):
    cases=scenarios(index)
    labels=[cases[j] for j in ALTS]
    center=1.+1./PERIODS[index]
    assert labels[ALTS.index(25)]==pulse(.30,center)
    for weight in (.15,.225,.30):
        for offset in (-.006,-.003,0.,.003,.006):
            if weight!=.30 or offset:
                labels.append(pulse(weight,center+offset))
    assert len(labels)==36 and len(set(map(str,labels)))==len(labels)
    # The original alias law and row 22 on the 40 s design coincide.
    # Retain both scenario identifiers, exactly as specified in the protocol.
    assert labels[0]=='alias'
    g=design(index)
    np.testing.assert_allclose(g.cov(labels[0]),g.cov(pulse(.30,1.016)),rtol=0.,atol=1.e-13)
    for shape in labels[1:]:
        p,t,hz=shape[-1]
        assert 0.<p<=.30 and t==18. and abs(hz-1.016)<=.075+1.e-12
        assert shape==pulse(p,hz)
    return labels


class Projected:
    """All densities are relative to the same Euclidean angular measure."""

    def __init__(self,g,labels):
        assert np.array_equal(g.c,np.eye(len(g.c))[-1])
        q=g.d+1
        self.basis=np.linalg.qr(g.x[:,:-1],mode='complete')[0][:,-q:]
        signal=self.basis.T@g.x[:,-1]
        self.cov=[g.cov(label) for label in labels]
        self.L=[]
        self.whiten=[]
        self.logdet=[]
        self.axes=[]
        self.means=[]
        for v in self.cov:
            l=np.linalg.cholesky(self.basis.T@v@self.basis)
            w=solve_triangular(l,np.eye(q),lower=True)
            s=w@signal
            size=1./np.linalg.norm(s)
            np.testing.assert_allclose(size,Fit(g,v).unit,rtol=1.e-10,atol=1.e-12)
            self.L.append(l)
            self.whiten.append(w)
            self.logdet.append(2.*np.log(np.diag(l)).sum())
            self.axes.append(s*size)
            self.means.append(signal*SHIFT*size)
        self.q=q

    def sample(self,rng,weights,n):
        members=rng.choice(len(weights),n,p=weights)
        y=np.empty((self.q,n))
        for j,count in enumerate(np.bincount(members)):
            if count:
                z=rng.normal(size=(self.q,count))
                y[:,members==j]=self.L[j]@z+self.means[j][:,None]
        return y

    def logs(self,y,alt,centered):
        # The log radius appears in every column and cancels in all ratios.
        f=[]
        h=[]
        for j in np.union1d(alt,centered):
            z=self.whiten[j]@y
            ss=np.einsum('ij,ij->j',z,z)
            null=-.5*(self.logdet[j]+self.q*np.log(ss))
            if j in centered:
                h.append(null)
            if j in alt:
                dot=self.axes[j]@z
                r=hyp1f1(self.q/2.,.5,.5*(SHIFT*dot)**2/ss)
                f.append(null-.5*SHIFT**2+np.log(r))
        f=np.array(f)
        h=np.array(h)
        if not (np.isfinite(f).all() and np.isfinite(h).all()):
            raise ArithmeticError('density calculation failed')
        return f,h


def validate(g,proj,index):
    # Work from full observations, with fresh nuisance shifts. Cross-check
    # each transformed pair and independently use original GLS residuals.
    rng=np.random.default_rng([4610097,index])
    y=rng.normal(size=(g.n,61))
    y+=g.x[:,:-1]@rng.normal(size=(g.x.shape[1]-1,y.shape[1]))
    f,h=proj.logs(proj.basis.T@y,np.arange(len(ALTS)),np.arange(len(proj.cov)))
    residual=[]
    errors=[]
    for j,v in enumerate(proj.cov):
        m=Fit(g,v)
        effect,se=m.evaluate(y)
        ss=g.d*(se/m.unit)**2+(effect/m.unit)**2
        residual.append(-.5*(m.offset+2*np.log(m.unit)+proj.q*np.log(ss)))
        i=j%len(ALTS)
        w,l=transform(g,proj.cov[i],v)
        a,b=log_ratio(w@y,l,SHIFT)
        errors.append(max(np.max(abs(a-(h[j]-h[i]))),np.max(abs(b-(f[i]-h[i])))))
    reference=np.asarray(residual)
    err=float(np.max(abs((h-h[0])-(reference-reference[0]))))
    assert err<1.e-9 and max(errors)<1.e-9
    return dict(direct_log_error=err,transformed_log_error=float(max(errors)),
                student_error=float(known_identity(g)))


def fit(proj,index):
    rng=np.random.default_rng([4610096,index])
    m,n=len(ALTS),len(proj.cov)
    uniform=np.ones(m)/m
    blocks=[]
    for _ in range(TRAIN//BLOCK):
        y=proj.sample(rng,uniform,BLOCK)
        f,h=proj.logs(y,np.arange(m),np.arange(n))
        ref=logsumexp(f,axis=0)-np.log(m)
        blocks.append(np.vstack([np.exp(f-ref),-np.exp(h-ref)]))
    ratios=np.ascontiguousarray(np.hstack(blocks))
    assert ratios.shape==(m+n,TRAIN) and np.isfinite(ratios).all()
    np.testing.assert_allclose(uniform@ratios[:m],1.,rtol=1.e-11,atol=1.e-11)
    equality=np.r_[np.ones(m),np.zeros(n)]
    def solve(alpha):
        price=np.r_[np.zeros(m),np.full(n,alpha)]
        def value_and_gradient(x):
            z=x@ratios
            length=np.hypot(z,.002)
            objective=price@x+.5*(z+length).mean()
            grad=price+(.5/TRAIN)*(ratios@(1.+z/length))
            return objective,grad
        result=minimize(value_and_gradient,np.r_[uniform,np.full(n,4./n)],jac=True,
                        method='SLSQP',bounds=[(0.,1.)]*m+[(0.,1./alpha)]*n,
                        constraints=dict(type='eq',fun=lambda v:equality@v-1.,jac=lambda v:equality),
                        options=dict(maxiter=350,ftol=1.e-9))
        if not np.isfinite(result.x).all():
            raise ArithmeticError('pilot failed')
        coef=np.where(result.x>1.e-6,result.x,0.)
        a,k=coef[:m],coef[m:]
        if not (a.sum()>0 and k.sum()>0):
            raise ArithmeticError('empty pilot support')
        a/=a.sum()
        assert np.min(coef)>=0 and abs(a.sum()-1.)<1.e-14
        return dict(size=alpha,pilot_cost=float(result.fun),iterations=int(result.nit),
                    converged=bool(result.success),solver=str(result.message),a=a.tolist(),k=k.tolist())
    return [solve(level) for level in LEVELS]


def integrate(proj,rec,seed):
    a=np.array(rec['a'])
    k=np.array(rec['k'])
    active=np.flatnonzero(a)
    tests=np.flatnonzero(k)
    rng=np.random.default_rng(seed)
    total=0.
    for _ in range(N//BLOCK):
        y=proj.sample(rng,a,BLOCK)
        f,h=proj.logs(y,active,tests)
        log_f=logsumexp(f+np.log(a[active,None]),axis=0)
        log_g=logsumexp(h+np.log(k[tests,None]),axis=0)
        value=-np.expm1(np.minimum(log_g-log_f,0.))
        assert value.shape==(BLOCK,) and np.all((0.<=value)&(value<=1.))
        total+=float(value.sum())
    assert N%BLOCK==0
    dual=rec['size']*k.sum()+total/N
    margin=np.sqrt(np.log(1000.*len(LEVELS)*len(NAMES))/(2*N))
    return dict(seed=seed,mean=total/N,dual=float(dual),margin=float(margin),upper=float(min(1.,dual+margin)))


def run(index):
    g=design(index)
    name=NAMES[index]
    labels=shapes(index)
    model=Projected(g,labels)
    checks=validate(g,model,index)
    rules=fit(model,index)
    power=float(nct.sf(g.student,g.d,SHIFT)+nct.cdf(-g.student,g.d,SHIFT))
    print(name,'checked',checks,'pilot status',[r['converged'] for r in rules],flush=True)
    for j,rule in enumerate(rules):
        rule.update(integrate(model,rule,[4620106,index,j]))
        rule['excluded']=rule['upper']<power-.10
        print(name,rule['size'],rule['upper'],power-.10,rule['excluded'],flush=True)
    return name,dict(design=signature(g),laws=labels,checks=checks,pilot_seed=[4610096,index],
                     known=power,target=power-.10,results=rules)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable numerical assertions')
    dest=Path(sys.argv[1])
    if dest.exists():
        raise FileExistsError(dest)
    archive=dict(alternatives=ALTS,pilot=TRAIN,draws=N,block=BLOCK,shift=SHIFT,
                 sources={f:digest(ROOT/f) for f in SOURCE},versions=versions())
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        archive['designs']=dict(pool.map(run,range(len(NAMES))))
    with dest.open('x') as stream:
        stream.write(json.dumps(archive,indent=2,allow_nan=False)+'\n')
