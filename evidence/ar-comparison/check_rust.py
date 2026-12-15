"""Independent dense GLS check on full and shortened output, using verification only."""
import json

import numpy as np
from scipy.linalg import toeplitz

from native import digest,L
from rust import ROOT,BINARY,RUST,stream
from simulation import TASKS,draw


def verify(name):
    m=draw(name,"verification",43)
    n=len(m.x)
    args=(m.x,m.tr,m.mask,m.spacing,[(m.ids,m.y)],1,len(m.ids))
    a,info,elapsed=stream(*args,n-1)
    b,_,_=stream(*args,L)
    a=a[0]
    assert np.isfinite(a).all(),info
    np.testing.assert_allclose(a[:,:,:3+L],b[0],atol=1.e-11,rtol=1.e-11)
    x=m.x
    df=n-x.shape[1]
    results={}
    for key,rows in zip(RUST,a):
        delta=[]
        for row,voxel in zip(rows,m.ids):
            noise=toeplitz(np.r_[1.,row[3:]])
            w=np.linalg.cholesky(noise)
            X=np.linalg.solve(w,x)
            y=np.linalg.solve(w,m.y[:,voxel].astype(float))
            q,r=np.linalg.qr(X)
            fit=np.linalg.solve(r,q.T@y)
            scale=np.linalg.norm(y-X@fit)/np.sqrt(df)
            se=np.linalg.norm(np.linalg.inv(r)[-1])*scale
            delta.append(np.abs(row[:3]-np.r_[fit[-1],se,df]))
        error=np.max(delta,axis=0)
        assert np.max(error)<1.e-8,(name,key,error)
        results[key]=error.tolist()
    return dict(task=name,hash=m.fingerprint(),targets=len(m.ids),max_error=results,
                check_seconds=elapsed,run=info[0],timing=info[1]["methods"])


if __name__=="__main__":
    cases=[]
    for task in TASKS:
        cases.append(verify(task))
        print(task,round(cases[-1]["check_seconds"],3),
              {k:round(x["seconds"],3) for k,x in cases[-1]["timing"].items()},flush=True)
    out=dict(sources={f:digest(ROOT/f) for f in ("check_rust.py","rust.py","simulation.py")},
             binary=digest(BINARY),cases=cases)
    (ROOT/"results/rust-check.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
