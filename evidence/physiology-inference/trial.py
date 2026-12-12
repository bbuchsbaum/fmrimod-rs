"""Development panels on fixed support versus broader background families."""
import numpy as np
from pathlib import Path
import json
import sys
import time

from physical import (fixed, slow, line, pulse, library, Library, Training, tail, Fit,
                      BREATH, HEART, CONTROL, multiplier, LAWS)
from optimizer import constrain


def family(mode, b=.286, h=1.016):
    if mode=='old':
        return LAWS
    base = CONTROL+[slow(a) for a in (0.,.15,.3,.4,.6)]
    if mode=='slow':
        return base
    if mode=='narrow':
        return [slow(a) for a in (0.,.15,.3,.4,.6)]
    if mode=='anchored':
        return CONTROL+[slow(a) for a in (.25,.4,.6)]+[line(w,b) for w in (.12,.25,.4)]
    if mode=='extended':
        return library([b],[h])
    if mode=='wide':
        return library()
    if mode=='population':
        return base+[line(w,f) for f in BREATH for w in (.12,.25,.4)]+[pulse(w,f) for f in HEART for w in (.15,.3)]
    if mode=='focus':
        return base+[line(w,b) for w in (0.,.12,.25,.4)]+[pulse(w,h) for w in (0.,.15,.3)]
    raise ValueError(mode)


def trial(name,mode,m,temp,out):
    g=fixed(name)
    grid=family(mode)
    lib=Library(g,grid)
    rng=np.random.default_rng([4610002,['white','respiratory','event','block','oscillatory'].index(name)])
    labels=[*grid,'long','resp','alias','pink','osc',slow(.26,2.5,72),line(.3,.305),line(.25,.269),pulse(.24,1.065)]
    wanted=CONTROL+['long','resp','alias','pink','osc',*labels[-4:]]
    t=time.perf_counter()
    train=Training(lib,grid,rng.normal(size=(g.n,m)),temperature=temp)
    check=Training(lib,labels,rng.normal(size=(g.n,m*2)),temperature=temp)
    valid=[]
    for shape in wanted:
        cov=g.cov(shape)
        actual=Fit(g,cov)
        y=np.linalg.cholesky(cov)@rng.normal(size=(g.n,5000))
        center,a=lib.project(y,temperature=temp)
        valid.append((center,a,actual.unit))
    data=dict(name=name,mode=mode,m=m,temp=temp,shapes=wanted,results={})
    for kind in ['squared','precision']:
        critical,meta=constrain(train,mode=kind)
        rad=check.ratio@critical
        scale=max(multiplier(g.d,check.shift[i],rad[i],.0485) for i in range(len(grid)))
        adj=max(1.,scale)
        risk=check.risk(critical*adj)
        metrics=[]
        for center,a,unit in valid:
            radius=adj*(critical@a)
            metrics.append([float((np.abs(center)<=radius).mean()),
                float(radius.mean()/(unit*g.student*g.c4)),
                float((np.abs(center+2.8*unit)>radius).mean())])
        data['results'][kind]=dict(meta=meta,critical=critical.tolist(),scale=scale,
           risk=risk[:len(grid)].tolist(),metrics=metrics)
        print(name,mode,temp,kind,round(time.perf_counter()-t,2),meta,round(scale,4),
              np.round(np.array(metrics)[[0,1,5,7,8,10,12,13],2],3),flush=True)
    out.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':
    trial(sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),Path(sys.argv[5]))
