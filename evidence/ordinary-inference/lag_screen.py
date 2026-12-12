"""Lag-moment and independent-run alternatives. Development only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import stdtrit

from diagnose import setup, digest, weights, correlation
from small_sample import geometry
from spatial_screen import neighborhood


def moments(x,geo,y,budget):
    """Project lag bases through the same residual space as the observations."""
    lag,same=geo[:2]
    q=np.linalg.qr(x)[0]
    m=np.eye(len(x))-q@q.T
    d=np.stack([same&(lag==j) for j in range(budget+1)]).astype(float)
    a=np.einsum('ijk,ljk->il',m@d@m,d)
    r=(m@y.reshape(len(x),-1)).reshape(y.shape)
    rhs=[]
    for b in d:
        i,j=np.where(np.triu(b))
        rhs.append((1 if b[0,0] else 2)*np.einsum('ijk,ijk->jk',r[i],r[j]))
    return np.linalg.solve(a,np.asarray(rhs).reshape(len(a),-1)).reshape(-1,*y.shape[1:])


def yule(acf,p,lag,same):
    # Strictly positive Toeplitz leading block gives a stationary Yule-Walker AR.
    toe=acf[abs(np.subtract.outer(np.arange(p+1),np.arange(p+1)))]
    if not np.isfinite(toe).all() or np.linalg.eigvalsh(toe)[0]<1e-8:
        return None
    phi=np.linalg.solve(toe[:-1,:-1],acf[1:p+1])[::-1]
    rho=np.empty(lag[same].max()+1)
    rho[:p+1]=acf[:p+1]
    for i in range(p+1,len(rho)):
        rho[i]=phi@rho[i-p:i]
    return rho[lag*same]*same


def arfit(x,y,geo,acf,p):
    sigma=yule(acf,p,*geo[:2])
    if sigma is None:
        return np.full(3,np.nan)
    l=np.linalg.cholesky(sigma)
    z=solve_triangular(l,np.column_stack((x,y)),lower=True,check_finite=False)
    r=np.linalg.qr(z,mode='r')
    df=len(x)-x.shape[1]
    s=abs(r[-1,-1])/np.sqrt(df)
    score=2*(df*np.log(s)+np.log(np.diag(l)).sum()+np.log(abs(np.diag(r)[:-1])).sum())
    return np.array([r[-2,-1]/r[-2,-2],s/abs(r[-2,-2]),score])


def metric(e,s,crit,truth):
    ok=np.isfinite(s)&(s>0)&np.isfinite(e)
    return dict(delivery=float(ok.mean()),coverage=float((abs(e[ok]-truth)<=crit*s[ok]).mean()),
                se_ratio=float(s[ok].mean()/e[ok].std(ddof=1)),width=float(2*crit*s[ok].mean()))


def compare(i,case,n):
    x,truth,spec=setup(i)
    geo=geometry(spec)
    y=neighborhood(i,case,n,x,spec,truth,3512006)
    df=len(x)-x.shape[1]
    crit=stdtrit(df,.975)
    mom=moments(x,geo,y,12)
    pos=mom[0]>1.e-8
    acf=mom/mom[0]
    target=acf[:,:,0]
    result={}
    # Normalize each scale independently, smooth the estimated lag moments.
    pooled=acf.mean(axis=2)
    for label,seq,valid in [('single',target,pos[:,0]),('shared',pooled,pos.all(axis=1)),
                            ('partial',.75*target+.25*pooled,pos.all(axis=1))]:
        seq[:,~valid]=np.nan
        out=[]
        orders=np.array([1,2,4,6])
        for p in orders:
            fits=np.stack([arfit(x,series,geo,coeff,p) for series,coeff in zip(y[:,:,0].T,seq.T)])
            out.append(fits)
            result[label+str(p)]=metric(fits[:,0],fits[:,1],crit,truth)
        fits=np.stack(out)
        for method,penalty in [('aic',2.),('bic',np.log(df))]:
            score=fits[:,:,2]+penalty*orders[:,None]
            best=np.where(np.isfinite(score),score,np.inf).argmin(axis=0)
            subset=fits[best,np.arange(n)]
            item=metric(subset[:,0],subset[:,1],crit,truth)
            item['selected']=[int(np.sum((best==k)&np.isfinite(subset[:,2]))) for k in range(4)]
            result[label+'_'+method]=item
    estimates=[]
    rows=np.array(spec['rows'])
    for r in range(2):
        inds=(rows//90)==r
        sig=correlation(.51,0,[90,90],rows[inds])
        g,_,_,_=weights(x[inds][:,[r,2]],np.array([0.,1.]),sig)
        estimates.append(g@y[inds,:,0])
    se=np.std(estimates,axis=0,ddof=1)/np.sqrt(2.)
    result['independent_run_t']=metric(np.mean(estimates,axis=0),se,stdtrit(1,.975),truth)
    print(i,case,*(f"{k}={v['coverage']:.3f}/{v['delivery']:.3f}" for k,v in result.items()
                   if k in ('single1','single4','single6','shared4','partial4','single_aic','independent_run_t')),
          flush=True)
    return dict(i=i,case=case,n=n,results=result)


if __name__=='__main__':
    report=dict(script=digest(Path(__file__)),panels=[])
    for i,case in [(i,'spatial') for i in (5,3,0,1,2,4,8,9)]+[(i,'minority') for i in (5,3,0)]:
        report['panels'].append(compare(i,case,int(sys.argv[2])))
        Path(sys.argv[1]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
