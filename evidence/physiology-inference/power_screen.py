"""Pre-outcome diagnostic for a fixed design and a pair of drift mixtures. See POWER.md."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import nct

from bound import log_ratio
from physical import ROOT,Fit,slow,digest
from research import read_design,signature,versions

SHIFT=2.8
LEVELS=(.05,.07)
TRAIN=16384


def transform(g,a,b):
    """Project out every direction in the design except the requested contrast."""
    norm=np.linalg.norm(g.c)
    if not np.isfinite(norm) or norm<=0:
        raise ValueError('unresolved contrast')
    direction=g.c/norm
    orthogonal=np.linalg.qr(direction[:,None],mode='complete')[0][:,1:]
    nuisance=g.x@orthogonal
    tested=g.x@direction/norm
    basis=np.linalg.qr(nuisance,mode='complete')[0][:,nuisance.shape[1]:]
    l=np.linalg.cholesky(basis.T@a@basis)
    w=solve_triangular(l,basis.T,lower=True)
    signal=w@tested
    rotate=np.linalg.qr(signal[:,None],mode='complete')[0]
    if rotate[:,0]@signal<0:
        rotate[:,0]*=-1.
    w=rotate.T@w
    unit=Fit(g,a).unit
    # Verify the full contrast, including nontrivial coefficient combinations.
    np.testing.assert_allclose(w@a@w.T,np.eye(g.d+1),rtol=1.e-8,atol=1.e-8)
    target=np.zeros((g.d+1,len(g.c)))
    target[0]=g.c
    np.testing.assert_allclose((w@g.x)*unit/norm,target/norm,rtol=1.e-8,atol=1.e-8)
    return w,np.linalg.cholesky(w@b@w.T)


def log_likelihood_ratios(rng,chol,n):
    # Each integrand and the pilot criterion are sign symmetric.
    z=rng.normal(size=(len(chol),n))
    z[0]+=SHIFT
    null,alt=log_ratio(z,chol,SHIFT)
    if not np.isfinite([null,alt]).all():
        raise ArithmeticError('direction likelihoods could not be resolved')
    return null-alt


def pilot(rng,chol):
    # Minimize the empirical convex dual in K >= 0 on independent draws.
    # K > 1/alpha cannot improve on the trivial upper bound of one.
    logs=np.concatenate([log_likelihood_ratios(rng,chol,1024) for _ in range(TRAIN//1024)])
    lr=np.sort(np.exp(np.minimum(logs,np.log(TRAIN*2.))))
    mass=np.cumsum(lr)/len(lr)
    def tune(alpha):
        j=np.searchsorted(mass,alpha)
        if j==len(lr) or lr[j]<=alpha:
            return 0.
        return float(1./lr[j])
    return np.array([tune(alpha) for alpha in LEVELS])


def assess(g,alternative,null,draws,seed):
    if not (0<=alternative<=1 and 0<=null<=1 and draws>0):
        raise ValueError('supply two fractions in [0,1] and a positive draw count')
    a,b=[g.cov(slow(v)) for v in (alternative,null)]
    _,chol=transform(g,a,b)
    children=np.random.SeedSequence(seed).spawn(2)
    tune,rng=map(np.random.default_rng,children)
    k=pilot(tune,chol)
    total=np.zeros(len(k))
    for start in range(0,draws,2048):
        lr=log_likelihood_ratios(rng,chol,min(2048,draws-start))
        for j,value in enumerate(k):
            if value==0:
                total[j]+=len(lr)
            else:
                total[j]-=np.expm1(np.minimum(0.,np.log(value)+lr)).sum()
    # One-sided union bound for the two size requirements, per invocation.
    margin=float(np.sqrt(np.log(1000*len(k))/(2*draws)))
    power=float(nct.sf(g.student,g.d,SHIFT)+nct.cdf(-g.student,g.d,SHIFT))
    values=[]
    for j,alpha in enumerate(LEVELS):
        estimate=float(alpha*k[j]+total[j]/draws)
        upper=min(1.,estimate+margin)
        values.append(dict(size=alpha,k=float(k[j]),dual_estimate=estimate,upper=upper,
                           status='excluded' if upper<power-.1 else 'inconclusive'))
    return dict(design=signature(g),alternative=alternative,null=null,seed=seed,
                pilot=TRAIN,draws=draws,margin=margin,known_power=power,criterion=power-.1,
                scope='One contrast. Sign-symmetric, nuisance-translation and scale-invariant tests. '
                      'No informative auxiliary measurements. Upper bounds cannot certify power.',
                versions=versions(),source={p:digest(ROOT/p) for p in ['power_screen.py','bound.py']},
                results=values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--alternative',type=float,required=True,help='fraction of slow drift under the effect')
    parser.add_argument('--null',type=float,required=True,help='fraction of slow drift under zero effect')
    parser.add_argument('--draws',type=int,default=250000)
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    with np.load(args.design,allow_pickle=False) as data:
        if set(data.files)!={'x','c','lengths','rows','tr'}:
            parser.error('design archive must contain only x, c, lengths, rows and tr')
        g=read_design(data)
    seed=np.random.SeedSequence().entropy if args.seed is None else args.seed
    answer=assess(g,args.alternative,args.null,args.draws,seed)
    with args.output.open('x') as handle:
        handle.write(json.dumps(answer,indent=2,allow_nan=False)+'\n')
    print(answer['scope'])
    for r in answer['results']:
        print(f"At size {r['size']:.0%}, upper bound {r['upper']:.3%}, "
              f"power target {answer['criterion']:.3%} is {r['status']}.")


if __name__=='__main__':
    main()
