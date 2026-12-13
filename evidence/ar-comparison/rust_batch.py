"""Run Rust maps in independent shards. Verify all inputs against the native job."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time

import numpy as np

from native import L,digest
from native_batch import BATCHES,CHUNK
from rust import BINARY,REPO,ROOT,RUST,stream
from simulation import draw,SHAPE,design,TASKS,oracle


def source_files():
    files=[ROOT/name for name in ("PROTOCOL.md","CANDIDATE.md","native_batch.py","native.py",
           "simulation.py","rust_batch.py","rust.py","public_data.py","public-pairs.json",
           "public_test.py","earlier.py","metrics.py","check_metrics.py","development.py","results/native-inputs.json","results/development.json")]
    for package in ("fmri-reg","fmri-noise"):
        top=REPO/"crates"/package
        files.append(top/"Cargo.toml")
        files.extend(sorted((top/"src").rglob("*.rs")))
    files.extend([REPO/f for f in ("Cargo.toml","Cargo.lock","crates/fmri-reg/examples/ar_comparison.rs",
                 "crates/fmri-reg/examples/ordinary.rs")])
    for group in ["ordinary-inference","physiology-inference"]:
        files.extend(sorted((ROOT.parent/group).glob("*.py")))
    return files


def metadata():
    return dict(batches=BATCHES,chunk=CHUNK,lags=L,methods=RUST,
                native=digest(ROOT/"results/native-inputs.json"),
                source={str(f.relative_to(REPO)):digest(f) for f in source_files()},
                binaries={f.name:digest(f) for f in [BINARY,BINARY.with_name("ordinary")]})


def check_lock():
    reference=(ROOT/"results/candidate.json").read_text()
    fresh=json.dumps(metadata(),sort_keys=True,indent=2)+"\n"
    if fresh!=reference:
        frozen=json.loads(reference)
        if directory_diff:=sorted(k for k,v in json.loads(fresh)["source"].items()
                                  if frozen["source"].get(k)!=v):
            raise ValueError(f"frozen sources changed {directory_diff}")
        raise ValueError("candidate binary or protocol differs from the lock")
    return sha256(reference.encode()).hexdigest()


def process(job):
    folder,providers,partition,task,start,lock=job
    filename=f"{partition}-{task}-{start:04}.npz"
    file=folder/filename
    if file.exists():
        with np.load(file) as z:
            assert z["lock"].item()==lock and len(z["inputs"])==CHUNK
        return 0.
    now=time.monotonic()
    inputs,known,shift,sd=[],[],[],[]
    n,tr,_,sp=TASKS[task]
    def maps():
        for i in range(start,start+CHUNK):
            m=draw(task,partition,i)
            inputs.append(m.fingerprint())
            known.append(oracle(task,m))
            shift.append(m.shifts)
            sd.append(m.sd)
            yield m.ids,m.y
    raw,info,elapsed=stream(design(task),tr,np.ones(SHAPE,bool),np.full(3,sp),maps(),
                            CHUNK,54,L,folder=folder)
    if (providers/filename).exists():
        with np.load(providers/filename) as z:
            np.testing.assert_equal(z["inputs"],inputs)
    assert raw.shape==(CHUNK,len(RUST),54,3+L) and n==len(design(task))
    temp=file.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(f,lock=lock,inputs=inputs,raw=raw,known=known,shift=shift,sd=sd,
                 info=json.dumps(info),elapsed=elapsed)
    temp.replace(file)
    return time.monotonic()-now


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("providers",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--mode",choices=["development","freeze","run"],default="development")
    a=p.parse_args()
    if a.mode=="freeze":
        with (ROOT/"results/candidate.json").open("x") as f:
            f.write(json.dumps(metadata(),sort_keys=True,indent=2)+"\n")
        print(check_lock())
        return
    folder=a.folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if a.mode=="run":
        lock=check_lock()
        jobs=[(folder,a.providers,s,t,i,lock) for s,t,k in BATCHES for i in range(0,k,CHUNK)]
    else:
        jobs=[(folder,a.providers,"development",t,100,digest(BINARY)) for t in ("block40","block28")]
    print(len(jobs),"shards,",a.workers,"workers",flush=True)
    begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for done,elapsed in enumerate(pool.map(process,jobs),1):
            if elapsed and (done<=3 or done%5==0 or done==len(jobs)):
                print(done,"of",len(jobs),"shards",round(time.monotonic()-begin,1),"s",
                      jobs[done-1][2:5],flush=True)


if __name__=="__main__":
    main()
