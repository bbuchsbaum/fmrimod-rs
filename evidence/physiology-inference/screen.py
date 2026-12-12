"""Development cost, power and support checks. No confirmatory seeds."""
import numpy as np
import time, json, sys
from pathlib import Path

from physical import Fit, slow, line, pulse
from trajectories import task
from protection import family, prepare

def check(name, mode, upper):
    g=task(name)
    grid,paths=family(mode,upper)
    rng=np.random.default_rng([4610005,['white','respiratory','repeat4','repeat8','faster','event','block'].index(name)])
    t=time.perf_counter()
    model=prepare(g,grid,paths,rng.normal(size=(g.n,1024)),rng.normal(size=(g.n,1536)))
    report=model.receipt
    timing=time.perf_counter()-t
    n=6000
    results=[]
    for shape in [(0.,0.),(.4,0.),(.95,0.),'long','resp','pink',slow(.29),slow(.55),line(.3,.31),pulse(.24,.975)]:
        v=g.cov(shape)
        y=np.linalg.cholesky(v)@rng.normal(size=(g.n,n))
        f=Fit(g,v)
        e,h,s=model.evaluate(y)
        results.append(dict(shape=shape,covered=float(np.mean(abs(e)<=h)),power=float(np.mean(abs(e+2.8*f.unit)>h)),
                         width=float(h.mean()/(g.student*f.unit*g.c4)),se_ratio=float(s.mean()/e.std(ddof=1))))
    print(name,mode,upper,'scale',round(model.scale,3),'seconds',round(timing,2),'anchors',len(report['anchors']),
          'power',np.round([v['power'] for v in results[:5]],3),'coverage',np.round([v['covered'] for v in results[:5]],3),flush=True)
    return dict(name=name,mode=mode,upper=upper,prep=report,seconds=timing,results=results)


if __name__=='__main__':
    ans=check(sys.argv[1],sys.argv[2],float(sys.argv[3]))
    Path(sys.argv[4]).write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
