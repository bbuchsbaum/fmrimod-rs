"""Fresh numerical upper limits for power uniformly over short and long mixtures."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import nct

from bound import geometry, log_ratio, verify
from physical import ROOT, digest, slow, fixed

PAIRS=[(0.,.10,3.85),(.15,.40,4.30),(0.,.25,4.69)]


def study():
    g=fixed('white')
    n=2000000
    delta=2.8
    power=nct.sf(g.student,g.d,delta)+nct.cdf(-g.student,g.d,delta)
    margin=float(np.sqrt(np.log(1000*len(PAIRS))/(2*n)))
    records=[]
    for j,(x,y,k) in enumerate(PAIRS):
        a,b=g.cov(slow(x)),g.cov(slow(y))
        w,c=geometry(g,a,b)
        chol=np.linalg.cholesky(c)
        checks=verify(w,g,a,b,chol,delta)
        seed=[4620053,j]
        rng=np.random.default_rng(seed)
        total=0.
        for start in range(0,n,8192):
            z=rng.standard_normal((len(w),min(n-start,8192)))
            z[0]+=delta
            null,alt=log_ratio(z,chol,delta)
            summand=-np.expm1(np.minimum(0.,np.log(k)+null-alt))
            assert np.isfinite(summand).all() and summand.min()>=0. and summand.max()<=1.
            total+=float(summand.sum())
        records.append(dict(seed=seed,alternative=x,null=y,k=k,checks=checks,mean=total/n,
                            upper_05=.05*k+total/n+margin,upper_07=.07*k+total/n+margin))
        print(x,y,records[-1]['upper_05'],records[-1]['upper_07'],flush=True)
    inputs=['FOCUS.md','POWER.md','path_bound.py','bound.py','physical.py',
            '../ordinary-inference/designs.py','../afni-reml/calibrated/study.py']
    return dict(shift=delta,draws_per_row=n,margin=margin,known_power=power,required_power=power-.1,
                pairs=records,sources={name:digest(ROOT/name) for name in inputs})


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(study(),allow_nan=False,indent=2)+'\n')
