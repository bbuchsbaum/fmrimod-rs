"""Misspecification, nested cutoffs and covariance-library development."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import stdtrit

from diagnose import setup, digest, correlation, weights
from small_sample import geometry
from pivots import Table, search


def matrix(label,spec,tr=2.):
    """All synthetic truth labels stay on the generator side of the study."""
    if isinstance(label,(tuple,list)):
        return correlation(*label,spec['lengths'],spec['rows'])
    lag,same=geometry(spec)[:2]
    def car(time):
        return np.exp(-lag*tr/time)
    def line(f,time):
        return car(time)*np.cos(2*np.pi*lag*tr*f)
    w=(lag==0).astype(float)
    if label=='long':
        z=.6*car(3.)+.4*car(50.)
    elif label=='persistent_white':
        z=.35*car(60.)+.65*w
    elif label=='long_short':
        z=.2*car(90.)+.25*car(4.)+.55*w
    elif label=='order2':
        # AR polynomial (1-.82B)(1-.47B), unit marginal variance.
        r,s=.82,.47
        u=((r+s)/(1+r*s)-s)/(r-s)
        z=u*r**lag+(1-u)*s**lag
    elif label=='fractional':
        # Approximate 1/f power spectrum with a log-uniform mixture of
        # continuous-time exponential covariances and independent noise.
        z=.2*w+.8*sum(car(t) for t in np.geomspace(.15,160.,16))/16
    elif label=='pink':
        z=sum(car(t) for t in np.geomspace(.2,200.,24))/24
    elif label=='resp':
        z=.45*w+.3*car(4.)+.25*line(.286,12.)
    elif label=='alias':
        z=.35*w+.35*car(5.)+.3*line(1.016,18.)
    elif label=='osc':
        z=.25*w+.75*line(.042,14.)
    elif label=='alternating':
        z=(-.32)**lag
    elif label=='change':
        u=np.array(spec['rows'])[:,None]
        mid=sum(spec['lengths'])/2
        z=np.where((u<mid)&(u.T<mid),.1**lag,np.where((u>=mid)&(u.T>=mid),.92**lag,0.))
    elif label=='scale':
        u=np.array(spec['rows'])
        v=np.where(u<sum(spec['lengths'])/2,1.,3.)
        z=.6**lag*v[:,None]*v
    else:
        raise ValueError(label)
    return same*z


def train(x,c,spec,grid,labels,z,tr=2.):
    """Evaluate the directional pivot under arbitrary positive-definite laws."""
    d=len(x)-x.shape[1]
    fits=[weights(x,c,matrix(pair,spec,tr)) for pair in grid]
    g=np.array([f[0] for f in fits])
    scale=np.array([f[1] for f in fits])
    j=len(labels)
    m=z.shape[1]
    ids=np.arange(m)
    k=np.empty((j,m),dtype=int)
    r,delta=[np.empty((j,m)) for _ in range(2)]
    for i,pair in enumerate(labels):
        v=matrix(pair,spec,tr)
        gt,st,rt,_=weights(x,c,v)
        y=np.linalg.cholesky(v)@z
        se=st*np.linalg.norm(rt@y,axis=0)/np.sqrt(d)
        rss=np.empty((len(grid),m))
        scores=np.empty_like(rss)
        for a,(_,_,res,offset) in enumerate(fits):
            e=res@y
            rss[a]=np.einsum('ij,ij->j',e,e)/d
            scores[a]=d*np.log(rss[a])+offset
        win=k[i]=scores.argmin(axis=0)
        r[i]=scale[win]*np.sqrt(rss[win,ids])/se
        delta[i]=((g@y)[win,ids]-gt@y)/se
    return Laws(k,r,delta,d,len(grid))


class Laws(Table):
    def __init__(self,k,r,delta,df,count):
        super().__init__(k,r,delta,df,None,None)
        self.j=count

    def subset(self,sl):
        return Laws(self.k[sl],self.r[sl],self.delta[sl],self.df,self.j)

    def fit(self):
        factors=self.scale()
        threshold=np.stack([self.regularized(a) for a in ALPHA])
        crosses=int(np.sum(np.diff(threshold,axis=0)<0))
        return factors,np.maximum.accumulate(threshold,axis=0),crosses

    def assess(self,factors,q,cross):
        sizes=np.array([self.risk(v[self.k])[0] for v in q]).T
        se=(self.c4*(self.r*factors[self.k]).mean(axis=1)/np.sqrt(1+(self.delta**2).mean(axis=1)))
        return dict(size=sizes.tolist(),ratio=se.tolist(),crossings=cross)


ALPHA=(.05,.01,.001)
EXTRA=['long','persistent_white','long_short','order2','fractional','pink','resp',
       'alias','osc','alternating','change','scale']
OFF=[(.995,0.),(.956,-.11),(.681,.273),(.735,-.732),(.873,.55),(.55,0.),(.826,-.478),
     (.765,.475),(.52,-.22),(.983,-.77),(.325,.07),(.1,-.42)]


def screen(i,m):
    x,_,spec=setup(i)
    c=np.array([0.,0.,1.])
    g=search()
    labels=g+EXTRA+OFF
    rng=np.random.default_rng([3512007,i])
    primary=train(x,c,spec,g,labels,rng.normal(size=(len(x),m)))
    evaluation=train(x,c,spec,g,labels,rng.normal(size=(len(x),m)))
    report=dict(i=i,m=m,inputs=labels)
    for name,n in [('grid',len(g)),('extended',len(g)+len(EXTRA))]:
        model=primary.subset(slice(0,n)).fit()
        stats=evaluation.assess(*model)
        report[name]=stats
        risk=np.array(stats['size'])
        print(i,name,stats['crossings'],'grid ranges',risk[:len(g)].min(axis=0),risk[:len(g)].max(axis=0),
              'off',np.round(risk[-len(OFF):,0],3),'extra',np.round(risk[len(g):-len(OFF),0],3),flush=True)
    return report


if __name__=='__main__':
    report=dict(script=digest(Path(__file__)),pivots=digest(Path(__file__).with_name('pivots.py')),panels=[])
    for i in [0,8,9,6,7]:
        report['panels'].append(screen(i,int(sys.argv[2])))
        Path(sys.argv[1]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
