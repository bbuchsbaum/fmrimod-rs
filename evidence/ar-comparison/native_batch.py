"""Run native estimators and write each shard atomically. No accuracy scoring."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from native import L,NATIVE,ROOT,Spm,digest,fit,verify
from simulation import draw

CHUNK=25
BATCHES=[(stream,task,count) for task in ("block40","block28")
         for stream,count in (("calibration",2000),("qualification",5000))]
BATCHES += [("transfer",t,1000) for t in ("event","slow","homogeneous")]


def metadata():
    return dict(programs=verify(),source={k:digest(ROOT/k) for k in
               ("simulation.py","native.py","spm_provider.m","native_batch.py","PROTOCOL.md")},
               batches=BATCHES, chunk=CHUNK,methods=NATIVE,lags=L)


def process(job):
    folder,stream,task,start,lock=job
    file=folder/f"{stream}-{task}-{start:04}.npz"
    if file.exists():
        with np.load(file) as z:
            assert z["lock"].item()==lock and len(z["inputs"])==CHUNK
        return 0.
    now=time.monotonic()
    inputs,raw,selected,elapsed=[],[],[],[]
    with Spm() as spm:
        for i in range(start,start+CHUNK):
            m=draw(task,stream,i)
            audit={}
            with tempfile.TemporaryDirectory(dir=folder) as d:
                values=fit(Path(d),m.x,m.tr,m.mask,m.spacing,m.y,m.ids,NATIVE,spm,audit=audit)
            inputs.append(m.fingerprint())
            raw.append(np.stack([values[method] for method in NATIVE]))
            selected.append([audit[key+"-memory"]["selected"] for key in ("AR","FAST")])
            elapsed.append([audit[method+"_s"] for method in NATIVE])
    data=np.stack(raw)
    assert data.shape==(CHUNK,len(NATIVE),len(m.ids),L+3)
    temp=file.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(f,lock=lock,inputs=inputs,raw=data,selected=selected,elapsed=elapsed)
    temp.replace(file)
    return time.monotonic()-now


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",default=6,type=int)
    p.add_argument("--run-frozen",action="store_true")
    a=p.parse_args()
    folder=a.folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/"native.json"
    current=json.dumps(metadata(),indent=2,sort_keys=True)+"\n"
    if manifest.exists():
        assert manifest.read_text()==current
    else:
        manifest.write_text(current)
    lock=digest(manifest)
    if a.run_frozen:
        assert (ROOT/"results/native-inputs.json").read_text()==current
        batches=BATCHES
    else:
        batches=[("verification","block40",CHUNK)]
    jobs=[(folder,s,t,i,lock) for s,t,k in batches for i in range(0,k,CHUNK)]
    print(len(jobs),"shards,",a.workers,"workers",lock,flush=True)
    begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for done,elapsed in enumerate(pool.map(process,jobs),1):
            if elapsed and (done<=3 or done%5==0 or done==len(jobs)):
                print(done,"of",len(jobs),"shards", round(time.monotonic()-begin,1),"s",
                      jobs[done-1][1:4],flush=True)


if __name__=="__main__":
    main()
