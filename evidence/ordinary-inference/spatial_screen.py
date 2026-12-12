"""Discovery screening only. No signal-free neighboring features assumed."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax, stdtr
from scipy.stats import t

from diagnose import PAIRS, setup, grid, correlation, weights, digest

BASE = Path(__file__).resolve().parent
# All arms use a common finite grid. Add negative lag-one and cancellation
# alternatives so white noise lies inside the model family.
def extended():
    return [(a,b/10) for a in (0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.975,.99)
            for b in range(-8,9,2) if a+b/10 != 0 or a==b==0]


def likelihood(x,spec,y,candidates,contrast=None):
    c = np.eye(x.shape[1])[-1] if contrast is None else contrast
    df=len(x)-np.linalg.matrix_rank(x)
    rg = np.empty((len(candidates),*y.shape[1:]))
    est,se = [np.empty((len(candidates),y.shape[1])) for _ in range(2)]
    flat = y.reshape(len(y),-1)
    for k,p in enumerate(candidates):
        sigma = correlation(*p,spec['lengths'],spec['rows'])
        g,scale,m,offset = weights(x,c,sigma)
        est[k]=g@y[:,:,0]
        out=rg[k].reshape(-1)
        for pos in range(0,flat.shape[1],2048):
            sl = slice(pos,pos+2048)
            rss = m@flat[:,sl]
            out[sl]=np.einsum('ij,ij->j',rss,rss)/df
        se[k]=np.sqrt(rg[k,:,0])*scale
        rg[k] = -.5*(df*np.log(rg[k])+offset)
    return rg-rg.max(axis=0),est,se


def posterior(loglike, effective, prior, method):
    # one posterior over discrete correlations per target
    own = loglike[:,:,0]
    if method=='independent':
        return softmax(own+prior[:,None],axis=0)
    if method=='common':
        return softmax(loglike.sum(axis=2)*effective/ loglike.shape[2]+prior[:,None],axis=0)
    if method=='robust':
        from scipy.special import logsumexp
        others = loglike[:,:,1:]
        marginal = logsumexp(others+prior[:,None,None],axis=0)
        borrow=np.logaddexp(others,marginal).sum(axis=2)
        return softmax(own+prior[:,None]+borrow*(effective-1)/(loglike.shape[2]-1),axis=0)
    if method=='eb':
        # EM mixing proportions from neighbors with weak base measure
        pi = np.broadcast_to(np.exp(prior[:,None]),own.shape)
        others = np.exp(loglike[:,:,1:])
        for _ in range(8):
            responsibilities = pi[:,:,None]*others
            responsibilities /= responsibilities.sum(axis=0)
            pi = (responsibilities.sum(axis=2)+np.exp(prior[:,None]))/loglike.shape[2]
        return softmax(own+np.log(pi*(1-1/effective)+np.exp(prior[:,None])/effective),axis=0)
    raise ValueError(method)


def dependence(x,y):
    q = np.linalg.qr(x)[0]
    r = (y.reshape(len(y),-1)-q@(q.T@y.reshape(len(y),-1))).reshape(y.shape)
    r /= np.linalg.norm(r,axis=0)
    cross = np.einsum('tbi,tbj->bij',r,r,optimize=True)
    return np.maximum(1,y.shape[2]**2/(cross**2).sum(axis=(1,2)))


def mixture(est,se,w,df,truth):
    center = np.sum(w*est,axis=0)
    sd = np.sqrt(np.sum(w*(df/(df-2)*se**2+(est-center)**2),axis=0))
    cdf = np.sum(w*stdtr(df,(truth-est)/se),axis=0)
    return dict(coverage=float(np.mean((cdf>=.025)&(cdf<=.975))),
                se_ratio=float(sd.mean()/center.std(ddof=1)),mean_se=float(sd.mean()))


def neighborhood(i,case,n,x,spec,truth,seed=3512002):
    rng=np.random.default_rng([seed,i,list(CASES).index(case)])
    p = PAIRS[i]
    related,other,depend = CASES[case]
    pars = [p]*(related+1)+[other]*(12-related)
    if case=='reverse' and i==0:
        pars=[p]+[(.95,0.)]*12
    common=rng.normal(size=(len(x),n))
    ans=np.empty((len(x),n,13))
    for j,pair in enumerate(pars):
        z=depend**.5*common+(1-depend)**.5*rng.normal(size=common.shape)
        y=np.linalg.cholesky(correlation(*pair,spec['lengths'],spec['rows']))@z
        # All neighbors can carry substantial arbitrary task effects and scale.
        if j:
            y*=np.exp(rng.uniform(-1,1,n))
            y+=x@rng.normal(size=(x.shape[1],n))
        else:
            y+=truth*x[:,-1,None]
        ans[:,:,j]=y
    return ans


CASES = dict(iid=(12,None,0.), spatial=(12,None,.45), edge=(6,(.4,0.),.45),
             minority=(0,(.4,0.),.45), clone=(12,None,1.), reverse=(0,(0.,0.),.45))


def evaluate(i,case,n):
    x,truth,spec = setup(i)
    y = neighborhood(i,case,n,x,spec,truth)
    params=extended()
    loglike,est,se=likelihood(x,spec,y,params)
    effective=dependence(x,y)
    df=len(x)-x.shape[1]
    result=dict(panel=i,case=case,n=n,effective=float(effective.mean()))
    for name,scores in [('individual',loglike[:,:,0]),('pooled',loglike.sum(axis=2))]:
        k=scores.argmax(axis=0)
        e,s=[v[k,np.arange(n)] for v in (est,se)]
        result[name]=dict(coverage=float(np.mean(abs(e-truth)<t.ppf(.975,df)*s)),
                          se_ratio=float(s.mean()/e.std(ddof=1)),mean_se=float(s.mean()))
    for approach in ['independent','common','robust','eb']:
        prior=np.full(len(params),-np.log(len(params)))
        w=posterior(loglike,effective,prior,approach)
        result[approach]=mixture(est,se,w,df,truth)
    print(i,case,round(effective.mean(),2),*(f"{v['coverage']:.3f}/{v['se_ratio']:.2f}"
        for v in result.values() if isinstance(v,dict)),flush=True)
    return result


if __name__=='__main__':
    cases=[(i,c) for i in (0,1,2,3,4,5,8,9) for c in ('spatial','edge','minority')]
    cases += [(i,c) for i in (0,3,5) for c in ('iid','clone','reverse')]
    Path(sys.argv[1]).write_text(json.dumps(dict(script=digest(Path(__file__)),
        design=digest(BASE/'diagnose.py'),results=[evaluate(i,c,1200) for i,c in cases]),indent=2)+'\n')
