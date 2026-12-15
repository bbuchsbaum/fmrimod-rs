"""Decompose fixed, independent and selected contrast errors on common targets."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.linalg import solve_triangular
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/'afni-reml'
sys.path.insert(0, str(PREV/'calibrated'))
from study import PAIRS, setup
from reference import correlation


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def grid():
    return [(a,b) for a in (0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.975,.99)
            for b in (-.8,-.6,-.4,-.2,0,.2,.4,.6,.8) if a+b>0 or a==b==0]


def weights(x,c,sigma):
    # Fixed-covariance unscaled residual map and slope influence vector.
    l = np.linalg.cholesky(sigma)
    w = solve_triangular(l,np.eye(len(x)),lower=True)
    q,r = np.linalg.qr(w@x)
    g = np.linalg.solve(r.T,c)
    constant = 2*(np.log(np.diag(l)).sum()+np.log(abs(np.diag(r))).sum())
    return (g@q.T)@w, np.linalg.norm(g), w-q@(q.T@w), constant


def descriptive(e,se,oracle,df):
    p = 2*t.sf(abs(e/se),df)
    exact = 2*norm.sf(abs(e/oracle))
    return dict(bias=e.mean(), sd=e.std(ddof=1), mean_se=se.mean(),
                rms_se=np.mean(se**2)**.5, mean_oracle_se=oracle.mean(),
                corr_abs_error_se=np.corrcoef(abs(e),se)[0,1],
                coverage=np.mean(p>.05), oracle_coverage=np.mean(exact>.05),
                abs_t95=np.quantile(abs(e/se),.95), abs_t99=np.quantile(abs(e/se),.99),
                rejection=[np.mean(p<=alpha) for alpha in (.05,.01,.001)])


def panel(i):
    x,truth,spec = setup(i)
    pair = PAIRS[i]
    c = np.array([0.,0.,1.])
    n = 10000
    df = len(x)-3
    def cov(p):
        return correlation(*p,spec['lengths'],spec['rows'])
    sigma = cov(pair)
    eps = np.linalg.cholesky(sigma) @ np.random.default_rng([3512001,i]).normal(size=(len(x),2*n))
    y = eps+x[:,2,None]*truth
    report = dict(pair=pair,truth=truth,n=n,df=df,seed=[3512001,i],
                  input_sha256=sha256(y.astype('<f8').tobytes()).hexdigest())
    # Compare a high-resolution AR grid and the prior ARMA grid augmented
    # with the generating shapes. Evaluation is at the same target y.
    ar = [(a/100,0.) for a in range(0,100,2)] + [(.95,0.),(.99,0.)]
    arma = grid()+[(.45,.25)]
    pairs = list(dict.fromkeys(ar+arma+[(.51,0.)]))
    score,est,se = [np.empty((len(pairs),2*n)) for _ in range(3)]
    oracle = np.empty(len(pairs))
    for k,p in enumerate(pairs):
        g,scale,m,offset = weights(x,c,cov(p))
        np.testing.assert_allclose(g@x,c,rtol=0,atol=1e-11)
        oracle[k] = np.sqrt(g@sigma@g)
        est[k] = g@y-truth
        for pos in range(0,2*n,2000):
            sl = slice(pos,pos+2000)
            residual = m@y[:,sl]
            rss = np.einsum('ij,ij->j',residual,residual)
            score[k,sl] = df*np.log(rss)+offset
            se[k,sl] = scale*np.sqrt(rss/df)
    target = np.arange(n)
    for tag,p in [('known',pair),('proxy',(.51,0.))]:
        k = pairs.index(p)
        report[tag] = descriptive(est[k,:n],se[k,:n],np.full(n,oracle[k]),df)
    for label,candidates in [('ar',ar),('arma',arma)]:
        idx = np.array([pairs.index(p) for p in candidates])
        winner = idx[np.argmin(score[idx],axis=0)]
        for mode,selected in [('self',winner[:n]),('independent',winner[n:])]:
            item = descriptive(est[selected,target],se[selected,target],oracle[selected],df)
            params = np.array(pairs)[selected]
            item.update(mean_shape=params.mean(axis=0).tolist(),upper_ar=np.mean(params[:,0]==.99))
            report[label+'_'+mode] = item
    print(i,[(k,round(v['coverage'],4),round(v['oracle_coverage'],4),round(v['mean_se']/v['sd'],3))
             for k,v in report.items() if isinstance(v,dict)],flush=True)
    return report


if __name__ == '__main__':
    result = dict(script=digest(Path(__file__)),design=digest(PREV/'calibrated/study.py'),
                  reference=digest(PREV/'reference.py'),numpy=np.__version__,scipy=scipy.__version__,
                  panels={i:panel(i) for i in (0,1,2,3,4,5,8,9)})
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
