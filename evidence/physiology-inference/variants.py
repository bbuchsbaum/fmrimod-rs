"""Diagnostic variants. Raw physical amplitudes independent of the target."""
import numpy as np
import sys
from pathlib import Path
from time import perf_counter
import json

from physical import Fit, slow, line, pulse, CONTROL
from protection import family, prepare
from trajectories import task


def widened(name, extra, upper=.60):
    grid, paths = family('paired', upper)
    labels={'pink':['pink'], 'frac':['pink','fractional'],
        'slow_white':['pink','fractional','long_short'],
        'mix':['pink','fractional','long_short','persistent_white'],
        'both':['pink','fractional',slow(.6,2.75,50.),slow(.3,4.,80.)],
        'tight':[slow(.25),slow(.4),slow(.45)],
        'only':[slow(.2),slow(.3),slow(.4),slow(.5)]}
    if extra in ('only','tight'):
        grid=labels[extra]+grid[12:]
        paths[0]=('drift',labels[extra][0],labels[extra][-1])
    else:
        grid+=labels[extra]
    return grid,paths


def study(name,extra,upper):
    g=task(name)
    lab,paths=widened(name,extra,upper)
    rng=np.random.default_rng([4610007,['white','respiratory','repeat4','faster'].index(name)])
    t=perf_counter()
    model=prepare(g,lab,paths,rng.normal(size=(g.n,1536)),rng.normal(size=(g.n,2048)))
    n=6000
    results=[]
    for shape in [(0.,0.),(.4,0.),(.95,0.),'long','resp','pink','fractional','long_short','persistent_white',slow(.33,2.75,62.),line(.31,.30),pulse(.2,1.06)]:
        v=g.cov(shape)
        f=Fit(g,v)
        y=np.linalg.cholesky(v)@rng.normal(size=(g.n,n))
        e,h,s=model.evaluate(y)
        results.append(dict(truth=shape,coverage=float(np.mean(abs(e)<=h)),
            width=float(h.mean()/g.student/f.unit/g.c4),se=float(s.mean()/e.std(ddof=1)),
            power=float(np.mean(abs(e+2.8*f.unit)>h))))
    print(name,extra,upper,round(perf_counter()-t,2),flush=True)
    return dict(name=name,variant=extra,upper=upper,model=model.receipt,results=results)


if __name__=='__main__':
    data=study(sys.argv[1],sys.argv[2],float(sys.argv[3]))
    Path(sys.argv[4]).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
