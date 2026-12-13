"""A separate matched workload on 50,000 voxels. No effect on scientific gates.

Each provider delivers one prespecified effect, SE, df and 24 correlations for
every voxel. The process times are descriptive because provider I/O differs.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

from analyze import save_json,sha
from native import NATIVE,Spm,fit,verify,digest
from rust import stream,BINARY
from rust_batch import check_lock
from simulation import draw

CONFIGS=(*NATIVE,"REML","local-AR6","FAST-Rust","adaptive")


def image(path,small):
    # Generate independent tiles of a verification design, then crop only
    # spatially to the desired grid. No noise labels leave this routine.
    shape=(15,15,3) if small else (50,50,20)
    volume=np.empty((128,*shape),dtype="<f4")
    index=10000
    for i in range(0,shape[0],21):
        for j in range(0,shape[1],21):
            for k in range(0,shape[2],3):
                m=draw("block40","verification",index)
                p=volume[:,i:i+21,j:j+21,k:k+3]
                p[:]=m.y.reshape(128,21,21,3)[:,:p.shape[1],:p.shape[2],:p.shape[3]]
                index+=1
    np.savez(path,x=m.x,spacing=m.spacing,mask=np.ones(shape,bool),y=volume.reshape(128,-1),tr=m.tr)
    return dict(shape=list(shape),columns=m.x.shape[1],rows=len(m.x),y=sha(volume),x=sha(m.x))


def rss(who):
    size=resource.getrusage(who).ru_maxrss
    return size/(2**20 if sys.platform=="darwin" else 1024)


def child(folder,method):
    with np.load(folder/"input.npz") as z:
        x,mask,y,spacing,tr=(z[k] for k in ("x","mask","y","spacing","tr"))
    ids=np.arange(y.shape[1])
    now=time.monotonic()
    cpu=time.process_time()
    audit={}
    if method in NATIVE:
        with tempfile.TemporaryDirectory(dir=folder) as work:
            def provider(spm):
                return fit(Path(work),x,float(tr),mask,spacing,y,ids,[method],spm,
                           full=True,audit=audit,lags=24)[method]
            if method.startswith("SPM"):
                with Spm() as spm:
                    rows=provider(spm)
            else:
                rows=provider(None)
        internal=audit[method+"_s"]
        setup=None
    else:
        result,info,elapsed=stream(x,float(tr),mask,spacing,[(ids,y)],1,len(ids),24,
                                  methods=[method],folder=folder)
        rows=result[0,0]
        setup=info[0]["setup_s"]
        internal=info[1]["methods"][method]["seconds"]
    end=time.monotonic()-now
    provider=resource.getrusage(resource.RUSAGE_CHILDREN)
    report=dict(method=method,elapsed_s=end,processing_s=internal,setup_s=setup,
       child_cpu_s=provider.ru_utime+provider.ru_stime,driver_cpu_s=time.process_time()-cpu,
       driver_rss_mib=rss(resource.RUSAGE_SELF),child_rss_mib=rss(resource.RUSAGE_CHILDREN),
       load=os.getloadavg()[0],input_y=sha(y),input_x=sha(x),output=sha(rows),
       delivered=int((np.isfinite(rows).all(axis=1)&(rows[:,1]>0)&(rows[:,2]>0)).sum()))
    assert rows.shape==(len(ids),27)
    np.save(folder/"rows.npy",rows)
    print(json.dumps(report))


def run(folder,small,repetitions,report):
    pin=check_lock()
    programs=verify()
    folder.mkdir(parents=True,exist_ok=True)
    root=folder/("pilot" if small else "full")
    root.mkdir(exist_ok=True)
    geometry=image(root/"input.npz",small)
    records=[]
    for k in range(repetitions):
        for method in np.random.default_rng([5129911,k]).permutation(CONFIGS):
            output=root/(str(k)+"-"+method+".json")
            first=root/(method+".npy")
            if output.exists():
                record=json.loads(output.read_text())
                assert record["lock"]==pin and first.exists()
            else:
                cmd=[sys.executable,"-u",str(Path(__file__).resolve()),str(root),"--method",method]
                proc=subprocess.run(cmd,capture_output=True,text=True)
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-1200:])
                record=json.loads(proc.stdout)
                record.update(lock=pin,rep=k)
                new=np.load(root/"rows.npy")
                if k==0:
                    np.save(first,new)
                z=np.load(first)
                np.testing.assert_allclose(new,z,atol=1e-6,rtol=1e-7,equal_nan=True)
                record.update(max_change=float(np.nanmax(np.abs(new-z))))
                save_json(output,record)
            assert record["input_y"]==geometry["y"] and record["input_x"]==geometry["x"]
            print(k,method,record["delivered"],round(record["elapsed_s"],2),flush=True)
            records.append(record)
    save_json(report,dict(geometry=geometry,settings=dict(repeats=repetitions,workers=1,
        providers=programs,candidate=pin,runner=digest(BINARY),source=digest(Path(__file__))),
        measurements=records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--method",choices=CONFIGS)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--repetitions",type=int,default=3)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.method:
        child(a.folder,a.method)
    else:
        run(a.folder,a.pilot,a.repetitions,a.report or a.folder/"timing.json")
