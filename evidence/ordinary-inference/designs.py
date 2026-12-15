"""Finite confirmation matrix. Rows, regressors and clocks are fixed before outcomes."""
from dataclasses import asdict,dataclass
import json
from pathlib import Path
import sys

import numpy as np

from diagnose import setup


@dataclass(frozen=True)
class Cell:
    id:str
    noise:object
    tr:float=2.
    minutes:int=3
    runs:int=2
    task:str='sin'
    gaps:str='old'
    nuisance:str='constant'
    arm:str='primary'
    n:int=20000
    signal:float=0.
    err:str='gaussian'


MAIN=[Cell('white',(0.,0.)),Cell('low',(.45,.25)),Cell('cancel',(.7,-.2)),
      Cell('memory',(.8,.6)),Cell('moderate',(.4,0.)),Cell('persistent',(.95,0.)),
      Cell('block',(.8,.6),task='legacy_block',signal=.5),
      Cell('event',(.8,.6),task='legacy_event',signal=.5),
      Cell('offgrid',(.963,-.135)),Cell('near_white',(.79,-.785)),Cell('edge',(.99,0.)),
      Cell('brief',(.55,.1),3.,3,1,'block','none','drift'),
      Cell('rapid',(.91,-.35),.5,3,1,'rapid','cluster','motion'),
      Cell('slow',(.48,.29),2.,5,2,'slow','scatter','motion'),
      Cell('multiband',(.78,.22),.8,5,1,'mixed','none','full'),
      Cell('mixed',(.73,-.27),1.5,5,2,'mixed','cluster','full'),
      Cell('longrun',(.55,.23),2.,20,1,'block','scatter','full'),
      Cell('tenmin',(.89,-.16),1.5,10,1,'rapid','cluster','motion'),
      Cell('fir',(.66,.24),2.,5,2,'fir','scatter','motion'),
      Cell('four',(.4,0.),2.,3,4,'block','none','drift'),
      Cell('eight',(.95,0.),3.,3,8,'slow','scatter','drift')]

STRESS=[
    Cell('above',(.995,0.),arm='stress'),
    Cell('short',(.4,0.),task='legacy_short',arm='stress'),
    Cell('heavy',(.4,0.),task='legacy_heavy',arm='stress'),
    Cell('multi_scale','long',arm='stress'),
    Cell('pink_slow','pink',arm='stress'),
    Cell('pink_event','fractional',.8,5,1,'rapid','scatter','motion','stress'),
    Cell('respiratory','resp',.5,3,1,'mixed','cluster','full','stress'),
    Cell('cardiac','alias',2.,5,2,'block','scatter','motion','stress'),
    Cell('oscillatory','osc',1.5,5,2,'block','cluster','full','stress'),
    Cell('second','order2',2.,5,1,'slow','none','drift','stress'),
    Cell('mixed_time','long_short',2.,5,2,'mixed','cluster','motion','stress'),
    Cell('alternating','alternating',2.,3,1,'rapid','none','drift','stress'),
    Cell('state','change',2.,3,4,'slow','none','motion','stress'),
    Cell('variance','scale',2.,3,8,'block','scatter','drift','stress'),
    Cell('high_motion',(.84,.12),2.,5,1,'mixed','severe','full','stress'),
    Cell('tails',(.8,.3),2.,5,1,'rapid','cluster','motion','stress',err='t4'),
    Cell('motion_burst',(.7,-.2),1.5,5,2,'mixed','scatter','full','stress',err='outliers'),
    Cell('hrf_delay',(.65,.2),2.,5,2,'slow','scatter','motion','stress',signal=1.,err='delay'),
    Cell('task_locked',(.55,0.),2.,5,2,'block','none','motion','stress',err='confound')]

TAIL=[Cell('tail_white',(0.,0.),arm='tail',n=200000),
      Cell('tail_persistent',(.95,0.),arm='tail',n=200000),
      Cell('tail_event',(.8,.6),task='legacy_event',arm='tail',n=200000)]

CELLS=MAIN+STRESS+TAIL
IDS=[c.id for c in CELLS]
assert len(set(IDS))==len(IDS)


def hrf(tr,delay=0.):
    # Fixed synthetic basis with a small undershoot, sampled at acquisition.
    t=np.maximum(np.arange(0.,34.,tr)-delay,0)
    h=(t/5)**5*np.exp(5-t)-(t/15)**15*np.exp(15-t)/6
    return h/h.max()


def stimulus(task,tr,n,rng):
    seconds=np.arange(n)*tr
    if task=='block':
        return ((seconds%40)<20).astype(float)
    if task=='mixed':
        return stimulus('block',tr,n,rng)+2*stimulus('rapid',tr,n,rng)
    low,high=(12.,23.) if task=='slow' else (1.5,5.)
    times=np.cumsum(rng.uniform(low,high,n*2))
    on=np.zeros(n)
    for i in np.rint(times/tr).astype(int):
        if i>=n: break
        on[i]+=1.
    return on


def regressors(task,tr,n,rng):
    on=stimulus(task,tr,n,rng)
    if task=='fir':
        # Peak at six seconds minus the mean over bins at 0 and 14 seconds.
        return np.column_stack([np.r_[np.zeros(j),on[:n-j]] for j in range(8)]),None
    reg=np.convolve(on,hrf(tr))[:n]
    lagged=np.convolve(on,hrf(tr,2.))[:n]
    unit=np.max(abs(reg))
    return (reg/unit)[:,None],lagged/unit


def standardize(x):
    scale=x.std(axis=0)
    if not np.isfinite(scale).all() or min(scale)<1.e-10:
        raise ValueError('unusable nuisance regressors')
    return (x-x.mean(axis=0))/scale


def covariates(n,tr,kind,rng):
    time=np.arange(n)*tr
    drift=np.column_stack([np.cos(np.pi*(np.arange(n)+.5)*k/n)
                           for k in range(1,1+int(n*tr/128))])
    out=[np.ones(n),drift]
    if kind in ('motion','full'):
        motion=np.cumsum(rng.normal(size=(n,6)),axis=0)
        out.append(standardize(motion))
    if kind=='full':
        # Independent nuisance time series with spectral structure. No
        # regressor is estimated from the target data in these simulations.
        out.append(standardize(np.cumsum(rng.normal(size=(n,5)),axis=0)))
        for freq in (.277,1.037):
            out.extend([np.cos(2*np.pi*time*freq),np.sin(2*np.pi*time*freq)])
    return np.column_stack(out)


def retained(n,gaps,rng):
    if gaps=='none': return np.arange(n)
    if gaps=='scatter':
        return np.delete(np.arange(n),rng.choice(n,n//10,replace=False))
    size=6 if gaps=='cluster' else 12
    hits=rng.choice(n//size,max(1,int(n/size*(.15 if gaps=='cluster' else .45))),replace=False)
    return np.delete(np.arange(n),(hits[:,None]*size+np.arange(size)).ravel())


def design(cell,index):
    if cell.gaps=='old':
        code={'sin':0,'legacy_short':6,'legacy_heavy':7,'legacy_block':8,'legacy_event':9}[cell.task]
        x,_,spec=setup(code)
        return x,np.array([0.,0.,1.]),spec,None
    n=round(cell.minutes*60/cell.tr)
    rng=np.random.default_rng([3602111,index])
    task,nuisance,rows,delayed=[],[],[],[]
    for run in range(cell.runs):
        u,h=regressors(cell.task,cell.tr,n,rng)
        z=covariates(n,cell.tr,cell.nuisance,rng)
        i=retained(n,cell.gaps,rng)
        task.append(u[i])
        nuisance.append(z[i])
        rows.extend((i+run*n).tolist())
        if h is not None: delayed.append(h[i])
    m=nuisance[0].shape[1]
    block=np.zeros((len(rows),m*cell.runs))
    pos=0
    for k,z in enumerate(nuisance):
        block[pos:pos+len(z),k*m:(k+1)*m]=z
        pos+=len(z)
    x=np.column_stack((block,np.vstack(task)))
    c=np.zeros(x.shape[1])
    if cell.task=='fir':
        c[-8:]=[-.5,0.,0.,1.,0.,0.,0.,-.5]
    else: c[-1]=1.
    return x,c,dict(lengths=[n]*cell.runs,rows=rows),np.concatenate(delayed) if delayed else None


if __name__=='__main__':
    out=[]
    for i,cell in enumerate(CELLS):
        x,c,spec,_=design(cell,i)
        assert np.linalg.matrix_rank(x)==x.shape[1]
        out.append(dict(index=i,cell=asdict(cell),design=list(x.shape),condition=float(np.linalg.cond(x))))
    print(len(out),'cases, worst design condition',max(o['condition'] for o in out))
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
