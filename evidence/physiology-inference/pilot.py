"""Development only. Compare calibration features and ranges by design."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.special import stdtr

from physical import (fixed, library, Library, Training, multiplier, slow, line, pulse, tail,
                      CONTROL, BREATH, HEART, LAWS)

def run(name, model, m):
    g = fixed(name)
    if model == 'old':
        grid = LAWS
    elif model == 'focus':
        grid = library([.286], [1.016])
    elif model == 'range':
        grid = library()
    elif model == 'broad':
        grid = library(BREATH, [])
    elif model == 'drift':
        grid = library([], [])
    else:
        raise ValueError(model)
    lib = Library(g, grid)
    rng = np.random.default_rng([4610001, ['white','respiratory','event','block','oscillatory'].index(name)])
    tests = [*grid, 'long', 'resp', 'alias', 'pink','osc',slow(.26,2.5,72),line(.3,.305),line(.25,.269),pulse(.24,1.065)]
    idx = [0,1,4,5]+list(range(len(grid), len(tests)))
    t = time.perf_counter()
    train = Training(lib, grid, rng.normal(size=(g.n,m)))
    check = Training(lib, tests, rng.normal(size=(g.n,m*2)))
    print(name, model, m, len(grid), 'fit seconds', round(time.perf_counter()-t,2), flush=True)
    se = train.factors()
    print('SE ratios', np.round((check.a@se)[idx],3),flush=True)
    for penalty,ridge in [(1.,.005),(4.,.001),(10.,.0003)]:
        critical, meta = train.solve(ridge=ridge,penalty=penalty)
        rad = check.ratio@critical
        risk = check.risk(critical)
        scale = max(multiplier(g.d, check.shift[i], rad[i]) for i in range(len(grid)))
        adj = max(1.,scale)
        width = rad.mean(axis=1)*adj/g.student
        after = check.risk(critical*adj)
        # Direct development power on independent outcomes for informative cases.
        out=[]
        for k in idx:
            shape = tests[k]
            from physical import Fit
            v=g.cov(shape)
            known=Fit(g,v)
            y=np.linalg.cholesky(v)@rng.normal(size=(g.n,2500))
            center,a=lib.project(y)
            power=(np.abs(center+2.8*known.unit)>adj*(critical@a)).mean()
            out.append(round(100*power,1))
        print('P',penalty,meta['iterations'],'worst before',round(max(risk[:len(grid)]),4),
              'adj',round(adj,4),'range',round(min(after[:len(grid)]),4),round(max(after[:len(grid)]),4), flush=True)
        print('white .4 memory .95 long resp alias pink osc altSlow altResp1 altResp2 altCard')
        print('risk',np.round(after[idx],4),flush=True)
        print('width',np.round(width[idx],3),'power',out,flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
