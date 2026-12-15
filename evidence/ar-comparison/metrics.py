"""Locked endpoints. A row has effect, standard error, df, then ACF from lag 1."""
import numpy as np
from scipy.linalg import solve_triangular, toeplitz
from scipy.special import stdtrit
from scipy.stats import t

from native import NATIVE
from rust import RUST

METHODS=NATIVE+RUST
PEERS=NATIVE+("REML",)
CANDIDATE="adaptive"
LEVEL=.05
POWER_GAP=.10


def acf_loss(rows,truth):
    # Last axis of truth includes lag zero. Leading axes can broadcast.
    return np.mean((rows[...,3:27]-truth[...,1:25])**2,axis=-1)


def forecast_loss(rows,truth,order=12):
    """Excess one-step prediction MSE divided by optimal MSE. A failed
    positive-definiteness check means an unavailable prediction."""
    a=np.concatenate([np.ones_like(rows[...,:1]),rows[...,3:3+order]],axis=-1)
    jj=np.abs(np.subtract.outer(np.arange(order),np.arange(order)))
    mat=a[...,jj]
    rhs=a[...,1:order+1]
    valid=np.isfinite(a).all(axis=-1)
    def solve(b,y):
        return np.linalg.solve(b,y[...,None])[...,0]
    def final(p):
        true=truth[...,jj]
        actual=truth[...,1:order+1]
        best=solve(true,actual)
        ratio=1.-np.sum(actual*best,axis=-1)
        dev=p-best
        cost=np.sum(dev*(true@dev[...,None])[...,0],axis=-1)/ratio
        # Require positive innovation variance as well as an invertible past.
        return np.where(valid & ((rhs*p).sum(axis=-1)<1.),cost,np.nan)
    try:
        np.linalg.cholesky(mat[valid])
    except np.linalg.LinAlgError:
        trial=mat[valid]
        valid[valid]=np.linalg.eigvalsh(trial)[...,0]>1.e-12
    p=np.full_like(rhs,np.nan)
    p[valid]=solve(mat[valid],rhs[valid])
    return final(p)


def interval(rows):
    effect,se,df=[rows[...,k] for k in range(3)]
    width=np.where((se>0)&(df>0),se*stdtrit(df,1.-LEVEL/2),np.nan)
    return np.stack([effect,width],axis=-1)


def angular_loss(acf,x,y):
    """One likelihood score per independently held-out series. No penalty
    adjustment or clipping for a failed Cholesky, and no refitting of shape."""
    n,p=x.shape
    assert y.shape==(n,len(acf)) and acf.shape[1]==n-1 and np.linalg.matrix_rank(x)==p
    u=np.linalg.qr(x,mode="complete")[0][:,p:]
    z=u.T@y.astype(float)
    norm=np.linalg.norm(z,axis=0)
    valid=norm>1e-10*np.linalg.norm(y.astype(float),axis=0)
    valid&=np.isfinite(acf).all(axis=1)
    result=np.full(len(acf),np.nan)
    if not valid.any():
        return result
    # Factor identical shapes only once, e.g. pooled SPM or discrete REML.
    shapes,inv=np.unique(acf[valid],axis=0,return_inverse=True)
    ids=np.flatnonzero(valid)
    for i,r in enumerate(shapes):
        indices=ids[inv==i]
        b=u.T@toeplitz(np.r_[1.,r])@u
        try:
            w=np.linalg.cholesky(b)
        except np.linalg.LinAlgError:
            continue
        a=solve_triangular(w,z[:,indices]/norm[indices],lower=True)
        result[indices]=np.log(np.diag(w)).mean()+.5*np.log(np.sum(a*a,axis=0))
    return result


def ci(sample,alpha=.05):
    """Paired independent units along axis zero. Other axes are preserved."""
    assert len(sample)>=2 and np.isfinite(sample).all()
    estimate=sample.mean(axis=0)
    radius=t.ppf(1-alpha/2,len(sample)-1)*sample.std(axis=0,ddof=1)/np.sqrt(len(sample))
    return np.stack((estimate,estimate-radius,estimate+radius),axis=-1)


def combined(a,b,alpha=.05):
    """Equal acquisition weights, independent maps and Welch degrees of freedom."""
    assert np.isfinite(a).all() and np.isfinite(b).all()
    mean=.5*(a.mean(axis=0)+b.mean(axis=0))
    va,vb=[z.var(axis=0,ddof=1)/len(z) for z in (a,b)]
    denom=va*va/(len(a)-1)+vb*vb/(len(b)-1)
    df=np.divide((va+vb)**2,denom,out=np.full_like(denom,np.inf),where=denom>0.)
    radius=.5*t.ppf(1-alpha/2,df)*np.sqrt(va+vb)
    return np.stack((mean,mean-radius,mean+radius),axis=-1)


def wilson(k,n):
    """Two-sided Wilson score limits for independent trials in one cell."""
    z=1.959963984540054
    with np.errstate(divide="ignore",invalid="ignore"):
        p=k/n
        center=(k+z*z*.5)/(n+z*z)
        radius=z*np.sqrt(k*(1.-p)+z*z*.25)/(n+z*z)
    return np.stack([p,center-radius,center+radius],axis=-1)


def evaluate(intervals,truth):
    """Map x method x law x location x effect (null, active) x (center, half)."""
    center,half=intervals[...,0],intervals[...,1]
    valid=np.isfinite(center)&np.isfinite(half)&(half>0.)
    covered=valid&(np.abs(center-truth)<=half)
    rejected=valid&(np.abs(center)>half)
    return valid,covered,rejected


def qualified(valid,covered):
    n=len(valid)
    successes=covered.sum(axis=0)
    delivered=valid.sum(axis=0)
    conditional=wilson(successes,delivered)
    joint=wilson(successes,n)
    failure=wilson(n-delivered,n)
    good=((conditional[...,1]>=.93)&(conditional[...,2]<=.97)&
          (joint[...,1]>=.93)&(joint[...,2]<=.97)&(failure[...,2]<=.01))
    return good,conditional,joint,failure


def threshold(intervals):
    # Ratio of midpoint to nominal half-width also handles an asymmetric
    # envelope. Use its empirical null quantile with no interpolation.
    x=intervals[...,0,:]
    good=np.isfinite(x).all(axis=-1)&(x[...,1]>0.)
    stat=np.where(good,np.abs(x[...,0])/x[...,1],np.nan)
    return np.nanquantile(stat,.95,axis=0,method="higher")


def adjusted_rejection(intervals,cutoff):
    x,h=intervals[...,0],intervals[...,1]
    return (np.isfinite(x)&np.isfinite(h)&(h>0.)&
            (np.abs(x)>h*cutoff[...,None]))
