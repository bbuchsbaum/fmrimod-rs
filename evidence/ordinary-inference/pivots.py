"""Design-only operating characteristics of selected-GLS pivots.

Integrate out the true GLS pivot conditional on the residual direction.
All calibration uses generated data and the supplied design, never the
coefficients, covariance or observations of the eventual target.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammaln, stdtr, stdtrit

from diagnose import PAIRS, setup, digest, correlation, weights
from spatial_screen import likelihood


def search():
    # Include true white exactly once. Include dissonant spectra, persistent
    # shapes and negative first lags. Several development truths are off grid.
    return [(a,b) for a in [0.,.15,.30,.45,.60,.70,.80,.875,.925,.95,.975,.99]
            for b in [-.8,-.6,-.4,-.2,0.,.2,.4,.6,.8] if a+b!=0 or a==b==0]


def bank(x,c,spec,grid,z,record=False):
    n,m=z.shape
    j=len(grid)
    d=n-x.shape[1]
    chol=[np.linalg.cholesky(correlation(*theta,spec['lengths'],spec['rows'])) for theta in grid]
    fits=[weights(x,c,l@l.T) for l in chol]
    g=np.array([f[0] for f in fits])
    scale=np.array([f[1] for f in fits])
    winners=np.empty((j,m),dtype=int)
    ratio,shift,observed,diff=[np.empty((j,m)) for _ in range(4)]
    for i,l in enumerate(chol):
        y=l@z
        rss=np.empty((j,m))
        scores=np.empty_like(rss)
        for k,(_,_,res,offset) in enumerate(fits):
            residual=res@y
            rss[k]=np.einsum('ij,ij->j',residual,residual)/d
            scores[k]=d*np.log(rss[k])+offset
        k=winners[i]=scores.argmin(axis=0)
        idx=np.arange(m)
        base=scale[i]*np.sqrt(rss[i])
        effect=g@y
        ratio[i]=scale[k]*np.sqrt(rss[k,idx])/base
        shift[i]=(effect[k,idx]-effect[i])/base
        diff[i]=scores[i]-scores[k,idx]
        observed[i]=effect[k,idx]/(ratio[i]*base)
    return Table(winners,ratio,shift,d,observed,diff)


class Table:
    def __init__(self,k,r,delta,df,tstat,lr):
        self.k,self.r,self.delta,self.df,self.tstat,self.lr=k,r,delta,df,tstat,lr
        self.j,self.m=k.shape
        self.norm=np.exp(gammaln((df+1)/2)-gammaln(df/2))/np.sqrt(df*np.pi)
        self.c4=self.norm*np.sqrt(2*np.pi)

    def sums(self,values):
        return np.stack([np.bincount(k,w,minlength=self.j)/self.m for k,w in zip(self.k,values)])

    def risk(self,radius):
        # Under true shape i, the oracle Student pivot T is independent
        # of all quantities computed on the normalized residual direction.
        # Reject if |T+delta| > radius*r.
        def density(x):
            return self.norm*(1+x*x/self.df)**(-.5*(self.df+1))
        l=self.delta-radius*self.r
        u=-self.delta-radius*self.r
        return (stdtr(self.df,l)+stdtr(self.df,u)).mean(axis=1),self.r*(density(l)+density(u))

    def bootstrap(self,alpha,base):
        # Scalar multiplier at each generating shape, holding base fixed
        # at the re-selected shape. Two applications give a second-level
        # studentized bootstrap. Integrate both levels by conditional t.
        start=base[self.k]
        f=np.ones(self.j)
        for _ in range(15):
            reject,jac=self.risk(f[:,None]*start)
            if np.max(abs(reject-alpha))<1.e-10:
                return f
            f+=np.clip((reject-alpha)/(jac*start).mean(axis=1),-f*.25,f*.25)
        raise RuntimeError('failed to find bootstrap root')

    def regularized(self,alpha,ridge=.005):
        # Approximate all shape-specific size equations simultaneously.
        # Work relative to Student cutoff. Ridge anchors weakly identified
        # directions at that cutoff instead of inverting small singular values.
        critical=stdtrit(self.df,1-alpha/2)
        w=np.ones(self.j)
        for _ in range(15):
            rejection,jac=self.risk(critical*w[self.k])
            a=self.sums(jac)*critical/(alpha*5.)
            b=(rejection-alpha)/(alpha*5.)+a@(w-1)
            target=1+np.linalg.solve(a.T@a+ridge*np.eye(self.j),a.T@b)
            if max(abs(target-w))<1.e-7:
                break
            w+=np.clip(target-w,-.15,.15)
            w=np.clip(w,.65,2.0)
        return critical*w

    def scale(self,ridge=.005):
        # Force the expected reported SE close to the unconditional SD.
        a=self.sums(self.r)*self.c4/np.sqrt(1+(self.delta**2).mean(axis=1))[:,None]
        w=1+np.linalg.solve(a.T@a+ridge*np.eye(self.j),a.T@(1-a.sum(axis=1)))
        return np.clip(w,.5,2.)

    def methods(self,alpha):
        q0=np.full(self.j,stdtrit(self.df,1-alpha/2))
        single=self.bootstrap(alpha,q0)*q0
        second=self.bootstrap(alpha,single)*single
        return dict(raw=q0,bootstrap=single,second=second,
                    simultaneous=self.regularized(alpha),
                    tight=self.regularized(alpha,ridge=.0005),
                    regular=self.regularized(alpha,ridge=.025))


def assess(e,s,radius,truth):
    return dict(coverage=float(np.mean(abs(e-truth)<=radius)),width=float(2*radius.mean()),
                se_ratio=float(s.mean()/e.std(ddof=1)))


def compare(x,c,spec,truth,y,grid,tab,q,se_mult,gamma=.005):
    lk,est,se=likelihood(x,spec,y[:,:,None],grid,c)
    lk=lk[:,:,0]
    k=lk.argmax(axis=0)
    ids=np.arange(len(k))
    e,s=est[k,ids],se[k,ids]
    result={name:assess(e,s*(se_mult[k] if name=='simultaneous' else 1.),s*quant[k],truth)
            for name,quant in q.items()}
    # Finite-grid nuisance comparator. Simple union bound with gamma spent
    # on testing shape membership by the exact Monte Carlo likelihood rank.
    alpha=.05-gamma
    quant=stdtrit(tab.df,1-alpha/2)
    crit=np.sort(tab.lr,axis=1)[:,tab.m-int(np.floor((tab.m+1)*gamma))]
    included=-2*lk<=crit[:,None]
    assert included.any(axis=0).all()
    lo=np.where(included,est-quant*se,np.inf).min(axis=0)
    hi=np.where(included,est+quant*se,-np.inf).max(axis=0)
    result['hull']=dict(coverage=float(np.mean((lo<=truth)&(truth<=hi))),width=float(np.mean(hi-lo)),
                        mean_retained=float(included.sum(axis=0).mean()))
    return result


def run(base,panels,m,n):
    x,_,spec=setup(base)
    grid=search()
    c=np.array([0.,0.,1.])
    z=np.random.default_rng([3512004,base]).normal(size=(len(x),m))
    tab=bank(x,c,spec,grid,z)
    q=tab.methods(.05)
    mult=tab.scale()
    out=dict(design=base,m=m,n=n,candidates=grid,critical={k:v.tolist() for k,v in q.items()},
             se_adjustment=mult.tolist(),results={})
    for name,quant in q.items():
        p,_=tab.risk(quant[tab.k])
        print(base,name,'size',p.min(),p.max(),'range',quant.min(),quant.max(),flush=True)
    for panel in panels:
        x,truth,spec=setup(panel)
        l=np.linalg.cholesky(correlation(*PAIRS[panel],spec['lengths'],spec['rows']))
        y=l@np.random.default_rng([3512005,panel]).normal(size=(len(x),n))+truth*x[:,-1,None]
        result=compare(x,c,spec,truth,y,grid,tab,q,mult)
        out['results'][panel]=result
        print(panel,*(f"{k}:{v['coverage']:.4f}/{v['width']:.3f}" for k,v in result.items()),
              'se',result['simultaneous']['se_ratio'],flush=True)
    return out


if __name__=='__main__':
    report=dict(script=digest(Path(__file__)),studies=[])
    for base,panels in [(0,range(6)),(8,[8]),(9,[9])]:
        report['studies'].append(run(base,panels,int(sys.argv[2]),int(sys.argv[3])))
        Path(sys.argv[1]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
