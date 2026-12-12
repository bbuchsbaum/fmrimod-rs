"""Supplementary sensitivity analysis with an explicit finite covariance list.

This comparator uses neither fitted labels to define the candidate family nor
other voxels. It promises a lower bound under a listed Gaussian shape. It may
be much too wide to meet the original two-sided coverage and precision gates.
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import logsumexp, stdtrit

from broader import matrix
from confirm import proportion
from designs import CELLS, IDS, design
from diagnose import digest, weights
from runner import ROOT, sha

LAWS=[(0.,0.),(.4,0.),(.45,.25),(.7,-.2),(.8,.6),(.95,0.),(.99,0.),
      'long','persistent_white','long_short','fractional','pink',
      'resp','alias','order2','osc','alternating','change','scale']
TESTS=[('white',[(0.,0.),(.4,0.),(.95,0.),(.8,.6),'long','pink','long_short',(.965,-.13)]),
       ('respiratory',['resp','pink',(.45,.25),(.95,0.),(.765,.34)]),
       ('oscillatory',['osc','alias','resp',(.4,0.),(.76,-.41)])]


def hull(score,estimate,se,d,weight=.05):
    # The arithmetic likelihood mixture has mean likelihood ratio one
    # under each law on the nuisance-free residual sphere. Allocate size
    # conditionally on that direction, which is independent of the exact
    # pivot for each candidate when it is true. Clip before exponentiation.
    logratio=logsumexp(score,axis=0)-np.log(len(score))-score
    alpha=np.minimum(1.,.05*((1-weight)+weight*np.exp(np.minimum(logratio,12.))))
    include=alpha<1.
    assert np.all(np.any(include,axis=0))
    quant=-stdtrit(d,alpha*.5)
    left=np.where(include,estimate-quant*se,np.inf).min(axis=0)
    right=np.where(include,estimate+quant*se,-np.inf).max(axis=0)
    return left,right,include.sum(axis=0),alpha


def check_sphere(x,spec,tr,cov,fits,y):
    n,p=x.shape
    r=np.linalg.qr(x,mode='complete')[0][:,p:]
    u=r.T@y
    u/=np.linalg.norm(u,axis=0)
    angular=[]
    restricted=[]
    for v,(_,_,m,offset) in zip(cov,fits):
        b=r.T@v@r
        angular.append(-.5*(np.linalg.slogdet(b)[1]+(n-p)*np.log(np.sum(u*np.linalg.solve(b,u),axis=0))))
        restricted.append(-.5*(offset+(n-p)*np.log(((m@y)**2).sum(axis=0))))
    delta=(np.array(angular)-angular[0])-(np.array(restricted)-restricted[0])
    err=float(np.max(abs(delta)))
    assert err<1.e-7
    return err


def study(index):
    name,pairs=TESTS[index]
    cell=CELLS[IDS.index(name)]
    x,c,spec,_=design(cell,IDS.index(name))
    n,p=x.shape
    d=n-p
    cov=[matrix(l,spec,cell.tr) for l in LAWS]
    fits=[weights(x,c,v) for v in cov]
    result=dict(design=name,inputs=[],geometry=x.shape)
    m=20000
    for j,pair in enumerate(pairs):
        seed=[3602131,index,j]
        v=matrix(pair,spec,cell.tr)
        unit=weights(x,c,v)[1]
        y=np.linalg.cholesky(v)@np.random.default_rng(seed).normal(size=(n,m))
        if j==0: result['sphere_error']=check_sphere(x,spec,cell.tr,cov,fits,y[:,:8])
        e,s,score=[np.empty((len(fits),m)) for _ in range(3)]
        for a,(g,k,proj,constant) in enumerate(fits):
            e[a]=g@y
            for pos in range(0,m,2048):
                sl=slice(pos,pos+2048)
                r=proj@y[:,sl]
                var=np.einsum('ij,ij->j',r,r)/d
                s[a,sl]=k*np.sqrt(var)
                score[a,sl]=-.5*(constant+d*np.log(var))
        lo,hi,kept,levels=hull(score,e,s,d)
        known=2*stdtrit(d,.975)*unit
        full_width=(np.max(e+stdtrit(d,.975)*s,axis=0)-np.min(e-stdtrit(d,.975)*s,axis=0)).mean()
        assert np.isfinite([lo,hi]).all() and np.all(lo<=hi)
        item=dict(label=pair,listed=pair in LAWS,independent_datasets=m,seed=seed,
                  input_sha256=sha(y.astype('<f8',copy=False).tobytes()),
                  coverage=proportion(int(((lo<=0)&(hi>=0)).sum()),m),
                  full_width=float(full_width),mean_width=float((hi-lo).mean()),
                  relative_to_oracle=float((hi-lo).mean()/known),mean_included=float(kept.mean()),
                  power=proportion(int(((lo+2.8*unit>0)|(hi+2.8*unit<0)).sum()),m))
        if pair in LAWS:
            a=LAWS.index(pair)
            item['true_mean_level']=float(levels[a].mean())
            item['known']=proportion(int((abs(e[a])<=stdtrit(d,.975)*s[a]).sum()),m)
            # Every accepted true-law interval lies in the closed hull.
            accept=(levels[a]<1)&(abs(e[a])<=(-stdtrit(d,levels[a]*.5))*s[a])
            assert np.all(~accept|((lo<=0)&(hi>=0)))
        result['inputs'].append(item)
        print(name,pair,round(item['coverage']['rate'],4),round(item['relative_to_oracle'],2),flush=True)
    return result


if __name__=='__main__':
    result=dict(sources={f:digest(ROOT/f) for f in ['finite.py','SUPPLEMENT.md','confirm.py','designs.py',
                'broader.py','diagnose.py']},laws=LAWS,studies=[])
    for i in range(len(TESTS)):
        result['studies'].append(study(i))
        Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
