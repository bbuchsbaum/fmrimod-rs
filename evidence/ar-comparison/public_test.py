"""Locked comparison across runs, with participants as the independent units."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import numpy as np

import earlier
from metrics import METHODS,angular_loss,interval
from native import NATIVE,ROOT,Spm,fit,digest,verify
from public_data import N,STUDIES
from rust import stream
from rust_batch import check_lock
from simulation import task

SEED=5127000


def load_pair(folder,pair,index):
    key=pair["study"]+"-"+pair["subject"]
    row=json.loads((folder/(key+".json")).read_text())
    assert row["source"]==pair and row["tr"]==STUDIES[pair["study"]][0]
    with np.load(folder/(key+".npz")) as archive:
        a=dict(archive)
    assert row["arrays"]=={k:sha256(v.tobytes()).hexdigest() for k,v in a.items()}
    tr=row["tr"]
    train=a["y0"]
    mask=a["mask"]
    # Draw coordinates before inspecting any second-run values. No masking,
    # replacement or outlier removal based on the intensities or scores.
    center=np.flatnonzero(np.abs(np.argwhere(mask)[:,2]-4)<=1)
    rng=np.random.default_rng([SEED,index])
    ids=np.sort(rng.choice(center,min(512,len(center)),replace=False))
    period=28. if tr==1 else 40.
    x,x2=[task(N,tr,period,[SEED+1,index],motion=a[f"motion{k}"]) for k in (0,1)]
    # A common intercept shift is needed only for isolated nonpositive
    # intensities after registration. Feed the same float32 image to all.
    shift=max(0.,1.-float(train.min()))
    if shift:
        train=train+np.float32(shift)
    test=a["y1"][:,ids]
    meta=dict(index=index,key=key,study=pair["study"],tr=tr,period=period,
              x=sha256(x.tobytes()).hexdigest(),x2=sha256(x2.tobytes()).hexdigest(),
              shift=shift,train=sha256(train.tobytes()).hexdigest(),
              ids=sha256(ids.astype("<i8").tobytes()).hexdigest(),
              support=int(mask.sum()),targets=len(ids))
    return x,x2,mask,a["spacing"],train,test,ids,meta


def predict(folder,x,x2,mask,spacing,train,test,ids,tr):
    audit={}
    with Spm() as spm,tempfile.TemporaryDirectory(dir=folder) as work:
        external=fit(Path(work),x,tr,mask,spacing,train,ids,NATIVE,spm=spm,
                     full=True,audit=audit,lags=len(x)-1)
    rust,details,elapsed=stream(x,tr,mask,spacing,[(ids,train)],1,len(ids),len(x)-1,folder=folder)
    audit.update(rust=details,rust_elapsed=elapsed)
    raw=np.concatenate([np.stack([external[k] for k in NATIVE]),rust[0]])
    assert raw.shape==(len(METHODS),len(ids),len(x)+2)
    loss=np.array([angular_loss(rows[:,3:],x2,test) for rows in raw])
    return dict(loss=loss,intervals=interval(raw),names=METHODS,
                estimates=sha256(raw.tobytes()).hexdigest(),audit=json.dumps(audit))


def process(job):
    folder,source,pair,index,lock,mode=job
    start=time.monotonic()
    key=pair["study"]+"-"+pair["subject"]
    filename=folder/(mode+"-"+key+".npz")
    if filename.exists():
        with np.load(filename) as z:
            assert z["lock"].item()==lock and json.loads(z["meta"].item())["index"]==index
        return key,0.
    x,x2,mask,spacing,train,test,ids,meta=load_pair(source,pair,index)
    if mode=="prediction":
        result=predict(folder,x,x2,mask,spacing,train,test,ids,meta["tr"])
    else:
        values,report=earlier.apply(x,meta["tr"],100+index,train[:,ids].astype(float),workers=1)
        result=dict(intervals=values.transpose(1,0,2),names=earlier.METHODS,
                    audit=json.dumps(report,default=lambda x:x.tolist()))
    temp=filename.with_suffix(".pending")
    with temp.open("wb") as file:
        np.savez(file,lock=lock,meta=json.dumps(meta),**result)
    temp.replace(filename)
    return key,time.monotonic()-start


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--mode",choices=["prediction","earlier","verify"],default="verify")
    p.add_argument("--staged-only",action="store_true")
    a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=True)
    verify()
    if a.mode=="verify":
        from simulation import draw
        m=draw("block40","verification",22)
        v=draw("block40","verification",23)
        ids=np.sort(m.ids)
        r=predict(a.folder,m.x,v.x,m.mask,m.spacing,m.y,v.y[:,ids],ids,m.tr)
        np.testing.assert_allclose(angular_loss(np.zeros((len(ids),127)),v.x,v.y[:,ids]),0.,atol=1e-12)
        assert np.isfinite(r["loss"]).all() and np.isfinite(r["intervals"]).all()
        print("Full prediction pipeline verified on independent verification maps")
        return
    lock=check_lock()
    assert digest(a.source/"public-pairs.json")==digest(ROOT/"public-pairs.json")
    pairs=json.loads((ROOT/"public-pairs.json").read_text())["chosen"]
    jobs=[(a.folder,a.source,pair,i,lock,a.mode) for i,pair in enumerate(pairs)
          if not a.staged_only or (a.source/(pair["study"]+"-"+pair["subject"]+".json")).exists()]
    print(a.mode,len(jobs),"pairs",flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for done,(key,elapsed) in enumerate(pool.map(process,jobs),1):
            print(done,"of",len(jobs),key,round(elapsed,2),"s",flush=True)


if __name__=="__main__":
    main()
