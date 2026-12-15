"""Development. Banded continuous REML, moment df, KR-type variance and HAC."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.special import stdtrit

from diagnose import PAIRS, setup, weights, correlation, digest
from spatial_screen import extended, likelihood


def geometry(spec):
    times = np.array(spec['rows'])
    runs = np.searchsorted(np.cumsum(spec['lengths']),times,side='right')
    same = runs[:,None]==runs
    lag = abs(times[:,None]-times)
    return lag,same,np.diff(times),np.diff(runs)==0


def solve(pair,xy,geo):
    # Exact innovation recursion with retained gaps, square root of a
    # tridiagonal covariance after the AR difference, reinitialize per run.
    a,b=pair
    gap,keep=geo[2:]
    lam=(a+b)*(1+a*b)/(1+2*a*b+b*b)
    decay=a**(gap-1)*keep
    d=a*decay
    off=(lam-a)*decay
    band=np.empty((2,len(xy)))
    band[0,0],band[1,-1]=1,0
    band[1,:-1]=off
    band[0,1:]=1-d*(d+2*off)
    l=cholesky_banded(band,lower=True,check_finite=False)
    z=xy.copy()
    z[1:]-=d[:,None]*xy[:-1]
    z=solve_banded((1,0),l,z,check_finite=False)
    q,r=np.linalg.qr(z[:,:-1])
    y=z[:,-1]
    rhs=q.T@y
    e=y-q@rhs
    df=len(y)-q.shape[1]
    s=np.sqrt(e@e/df)
    # Last regressor coefficient and scaled SE via triangular R.
    return df*np.log(s)+np.log(l[0]).sum()+np.log(abs(r.diagonal())).sum(),rhs[-1]/r[-1,-1],s/abs(r[-1,-1])


def adjust(pair,x,geo,arma=True,h=2e-5):
    # Expected information, natural marginal variance s and shape parameters.
    # Scale equivariance lets us work at s=1. Finite differences are used
    # only in this research comparator.
    lag,same=geo[:2]
    def matrix(a,b):
        locs=np.arange(lag.max())
        lam=(a+b)*(1+a*b)/(1+2*a*b+b*b)
        return np.r_[1.,lam*a**locs][lag]*same
    v=matrix(*pair)
    n=3 if arma else 2
    inv=solve_triangular(np.linalg.cholesky(v),np.eye(len(x)),lower=True,check_finite=False)
    q,r=np.linalg.qr(inv@x)
    b=1/r[-1,-1]**2
    g=(inv.T@q[:,-1])/r[-1,-1]
    m=inv-q@(q.T@inv)
    p=m.T@m
    vs=[v]
    sec=np.zeros((n,n))
    for i,d in enumerate(np.eye(2)[:n-1]*h,1):
        vp=matrix(*(pair+d))
        vm=matrix(*(pair-d))
        vs.append((vp-vm)/(2*h))
        sec[i,i]=g@(vp-2*v+vm)@g/h**2
        sec[0,i]=sec[i,0]=g@vs[-1]@g
    if arma:
        mixed=sum(j*k*matrix(*(pair+np.array([j,k])*h)) for j in (1,-1) for k in (1,-1))/(4*h*h)
        sec[1,2]=sec[2,1]=g@mixed@g
    pv=p@np.array(vs)
    info=.5*np.einsum('ijk,lkj->il',pv,pv)
    if np.linalg.cond(info)>1e9:
        return None
    w=np.linalg.inv(info)
    vg=np.array(vs)@g
    u=vg@g/b
    df=2/(u@w@u)
    ratio=1+2*np.sum(w*(vg@p@vg.T-.25*sec))/b
    return df,ratio


def summaries(e,s,q,truth,n):
    if not len(e):
        return dict(delivery=0.)
    dev=np.asarray(e)-truth
    return dict(delivery=len(e)/n,coverage=float(np.mean(abs(dev)<=np.array(s)*q)),
        se_ratio=float(np.mean(s)/dev.std(ddof=1)) if len(e)>1 else None,mean_se=float(np.mean(s)),
        width=float(2*np.mean(np.array(s)*q)))


def hac(x,y,spec,truth):
    # Working AR(.51). Normalize a Bartlett sandwich by its exact expectation
    # and moment-match its df under the working model. No white fallback.
    lag,same=geometry(spec)[:2]
    l=np.linalg.cholesky(correlation(.51,0.,spec['lengths'],spec['rows']))
    z=solve_triangular(l,np.column_stack((x,y)),lower=True)
    q,r=np.linalg.qr(z[:,:x.shape[1]])
    g=q[:,-1]/r[-1,-1]
    e=g@z[:,x.shape[1]:]
    m=np.eye(len(x))-q@q.T
    err=m@z[:,x.shape[1]:]
    result={}
    for width in (4,12,30,60):
        k=same*np.maximum(1-lag/(width+1),0)
        b=g[:,None]*k*g
        a=m@b@m
        df=a.trace()**2/(a*a).sum()
        for mode in ('HC2','moment'):
            if mode=='HC2':
                tmp=err/np.sqrt(m.diagonal())[:,None]
                var=(tmp*(b@tmp)).sum(axis=0)
                crit=stdtrit(len(x)-x.shape[1],.975)
            else:
                var=(err*(b@err)).sum(axis=0)*(g@g)/a.trace()
                crit=stdtrit(df,.975)
            result[f'{mode}{width}']=summaries(e,np.sqrt(var),crit,truth,len(e))
            result[f'{mode}{width}']['moment_df']=float(df)
    return result


def panel(i,n):
    x,truth,spec=setup(i)
    geo=geometry(spec)
    pair=PAIRS[i]
    rng=np.random.default_rng([3512003,i])
    cov=correlation(*pair,spec['lengths'],spec['rows'])
    y=np.linalg.cholesky(cov)@rng.normal(size=(len(x),n))+truth*x[:,-1,None]
    results=hac(x,y,spec,truth)
    grid=extended()
    loglike,est,se=likelihood(x,spec,y[:,:,None],grid)
    best=loglike[:,:,0].argmax(axis=0)
    df=len(x)-x.shape[1]
    crit=stdtrit(df,.975)
    results['finite']=summaries(est[best,np.arange(n)],se[best,np.arange(n)],crit,truth,n)
    for model in ['ar','arma']:
        problems=Counter()
        summary={name:[] for name in ('conditional','satterthwaite','adjusted')}
        gains=[]
        for j,k in enumerate(best):
            xy=np.column_stack((x,y[:,j]))
            def obj(p):
                return solve(p,xy,geo)[0]
            fit=minimize_scalar(lambda a:obj((a,0.)),bounds=(0.,.99),method='bounded',
                                options={'xatol':1.e-7})
            p=min([(fit.x,0.),(0.,0.),(.99,0.)],key=obj)
            ok=fit.success
            if model=='arma':
                fits=[minimize(obj,init,method='L-BFGS-B',bounds=[(0.,.99),(-.95,.95)],
                               options={'ftol':1e-11}) for init in [grid[k],p]]
                successful=[f for f in fits if f.success]
                ok=bool(successful)
                if ok:
                    p=min(successful,key=lambda f:f.fun).x
                    diff=obj(grid[k])-obj(p)
                    if diff < -1e-6:
                        problems['worse_than_grid']+=1
                        continue
                    gains.append(diff)
            if not ok:
                problems['convergence']+=1
                continue
            _,e,s=solve(p,xy,geo)
            if j<5:
                g,scale,m,offset=weights(x,np.array([0.,0.,1.]),correlation(*p,spec['lengths'],spec['rows']))
                sig=np.linalg.norm(m@y[:,j])/np.sqrt(df)
                np.testing.assert_allclose([obj(p),e,s],[df*np.log(sig)+offset/2,g@y[:,j],scale*sig],
                                           rtol=1e-8,atol=1e-8)
            summary['conditional'].append([e,s,crit])
            if min(p[0],.99-p[0],.95-abs(p[1]))<=1e-6:
                problems['boundary']+=1
                continue
            adj=adjust(np.array(p),x,geo,model=='arma')
            if adj is None:
                problems['ill_conditioned']+=1
                continue
            nu,mult=adj
            if nu<.5 or not np.isfinite(nu):
                problems['unstable_df']+=1
                continue
            quant=stdtrit(nu,.975)
            summary['satterthwaite'].append([e,s,quant])
            if mult>0:
                summary['adjusted'].append([e,s*np.sqrt(mult),quant])
            else:
                problems['nonpositive']+=1
        for tag,data in summary.items():
            results[model+'_'+tag]=summaries(*(np.asarray(data).reshape(-1,3).T),truth,n)
        results[model+'_failures']=dict(problems)
        if gains:
            results['mean_loss_finite']=float(np.mean(gains))
    print(i,*(f"{k}:{v['coverage']:.3f}/{v['delivery']:.3f}" for k,v in results.items()
             if isinstance(v,dict) and 'coverage' in v),flush=True)
    return dict(panel=i,n=n,results=results)


if __name__=='__main__':
    x,_,spec=setup(0)
    xx=geometry(spec)
    checks={}
    for a in [.4,.8,.95,.99]:
        p=np.array([a,0.])
        checks[a]=adjust(p,x,xx,False)
        np.testing.assert_allclose(adjust(p,x,xx,False,1.e-5),checks[a],rtol=2e-5)
    print(checks,flush=True)
    path=Path(sys.argv[1])
    report=dict(script=digest(Path(__file__)),ar1=checks,panels=[])
    for i in (5,3,0,1,2,4,8,9):
        report['panels'].append(panel(i,int(sys.argv[2])))
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
