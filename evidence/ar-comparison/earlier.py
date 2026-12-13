"""Evaluate prior uncertainty procedures on the identical target series.

These methods receive no neighboring voxels. Each half-width goes with its
own effect. Never turn a calibrated half-width into a reported standard error.
For the asymmetric envelope the center below is only the interval midpoint.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import stdtrit

from native import ROOT
from native_batch import CHUNK
from rust_batch import check_lock
from simulation import TASKS,design,draw

sys.path.insert(0,str(ROOT.parent/"physiology-inference"))
from interval import Prepared, geometry
from finite import LAWS,hull
from broader import matrix
from diagnose import weights
import runner

METHODS=("directional-base","directional","envelope","fixed","population")
SEED=5126000


def envelope(x,c,spec,tr,y):
    df=len(x)-len(c)
    fits=[weights(x,c,matrix(shape,spec,tr)) for shape in LAWS]
    out=np.empty((y.shape[1],2))
    for i in range(0,y.shape[1],2048):
        part=y[:,i:i+2048]
        e,se,score=[np.empty((len(fits),part.shape[1])) for _ in range(3)]
        for j,(g,k,proj,constant) in enumerate(fits):
            e[j]=g@part
            r=proj@part
            var=np.einsum("ij,ij->j",r,r)/df
            se[j]=k*np.sqrt(var)
            score[j]=-.5*(constant+df*np.log(var))
        lo,hi,_,_=hull(score,e,se,df)
        out[i:i+len(lo)]=np.column_stack([.5*(lo+hi),.5*(hi-lo)])
    return out


def apply(x,tr,index,y,workers=2):
    n=len(x)
    c=np.eye(x.shape[1])[-1]
    spec=dict(lengths=[n],rows=list(range(n)))
    seed=[SEED,index]
    z=np.random.default_rng(seed+[0]).standard_normal((n,2048))
    now=time.monotonic()
    # Re-use the same independent calibration bank across all targets and
    # batches in one acquisition. No generated calibration map is used here.
    receipts={"seed":seed,"workers":workers}
    a=[]
    first=None
    for start in range(0,y.shape[1],63000):
        batch,info=runner.run(x,c,spec,z,y[:,start:start+63000],workers=workers,block=256)
        if first is None:
            first=info
        else:
            assert info["calibration"]==first["calibration"]
        a.append(batch)
    receipts["directional"]=first
    receipts["directional_seconds"]=time.monotonic()-now
    a=np.concatenate(a)
    out=[np.column_stack([a[:,0],a[:,1]*stdtrit(n-len(c),.975)]),
         np.column_stack([a[:,0],a[:,3]])]
    now=time.monotonic()
    out.append(envelope(x,c,spec,tr,y))
    receipts["envelope_seconds"]=time.monotonic()-now
    g=geometry(x,c,[n],np.arange(n),tr)
    for k,mode in enumerate(("fixed","population"),1):
        now=time.monotonic()
        fit=Prepared(g,seed+[k],mode)
        result=fit.apply(y)
        out.append(np.column_stack([result.estimate,.5*(result.upper-result.lower)]))
        receipts[mode]=fit.receipt
        receipts[mode+"_seconds"]=time.monotonic()-now
    assert len(out)==len(METHODS)
    return np.stack(out,axis=1),receipts


def run(folder,task,mode,workers):
    folder.mkdir(parents=True,exist_ok=True)
    dev=mode=="development"
    lock="development" if dev else check_lock()
    target=folder/f"{mode}-{task}.npz"
    if target.exists():
        with np.load(target) as z:
            assert z["lock"].item()==lock
        return
    parts=[("development",CHUNK)] if dev else [("calibration",2000),("qualification",5000)]
    m=sum(k for _,k in parts)
    data=np.empty((TASKS[task][0],m*54),order="F",dtype=np.float64)
    hashes=[]
    for part,count in parts:
        for i in range(count):
            sample=draw(task,part,i+(100 if dev else 0))
            offset=len(hashes)*54
            data[:,offset:offset+54]=sample.y[:,sample.ids]
            hashes.append(sample.fingerprint())
    print(task,"generated",len(hashes),"maps",flush=True)
    estimates,receipt=apply(design(task),TASKS[task][1],list(TASKS).index(task),data,workers)
    values=estimates.reshape(m,54,len(METHODS),2).transpose(0,2,1,3)
    temp=target.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(f,lock=lock,inputs=hashes,methods=METHODS,intervals=values,
                 metadata=json.dumps(receipt,default=lambda x:x.tolist()))
    temp.replace(target)
    print(task,"complete",values.shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--mode",choices=["development","frozen"],default="development")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--task",choices=["block40","block28","both"],default="both")
    a=p.parse_args()
    for name in (["block40","block28"] if a.task=="both" else [a.task]):
        run(a.folder,name,a.mode,a.workers)
