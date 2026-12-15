"""Cost of a reusable fixed-frequency interval. Preload all inputs, time only the named stages."""
import gc
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from physical import digest,ROOT
from trajectories import task
from research import calibrate,freeze,Reused,packed,versions
from receipts import THREADS,array_hash,design_info

N=50000
BATCH=1024
CASES=['white','respiratory']


def rss():
    # macOS reports bytes, Linux reports KiB. This is a whole-process high-water mark.
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value/(2**20 if sys.platform=='darwin' else 1024))


def measure(fn):
    wall=time.perf_counter()
    cpu=time.process_time()
    value=fn()
    return value,dict(wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu)


def run(index):
    assert all(os.getenv(k)=='1' for k in THREADS)
    g=task(CASES[index])
    seed=[4610050,index]
    training=[4610051,index]
    y=np.random.default_rng(seed).normal(size=(g.n,N))
    baseline=rss()
    def prep():
        return calibrate(g,'fixed',training,.286,1.016)
    # Untimed warm-up exercises every step on this geometry.
    warm=prep()
    warm.apply(y[:,:BATCH])
    code=packed(freeze(warm,'fixed',.286,1.016))
    Reused(g,json.loads(code)).apply(y[:,:BATCH])
    del warm
    records=[]
    for i in range(3):
        gc.collect()
        model,make=measure(prep)
        data=packed(freeze(model,'fixed',.286,1.016))
        first,apply=measure(lambda:model.apply(y,batch=BATCH))
        del model
        replay,load=measure(lambda:Reused(g,json.loads(data)))
        second,repeat=measure(lambda:replay.apply(y,batch=BATCH))
        assert first.delivered.all() and second.delivered.all()
        error=0.
        for key in ['estimate','lower','upper','diagnostic_se']:
            a,b=getattr(first,key),getattr(second,key)
            np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-12)
            error=max(error,float(np.max(abs(a-b))))
        record=dict(repetition=i,prepare=make,apply=apply,reload=load,reapply=repeat,
                    import_and_input_high_water_mib=baseline,peak_mib=rss(),max_error=error,
                    bank_bytes=len(data),lower=array_hash(first.lower),upper=array_hash(first.upper))
        records.append(record)
        del replay,first,second
    assert len({(r['lower'],r['upper']) for r in records})==1
    return dict(name=CASES[index],geometry=design_info(g),targets=N,batch=BATCH,workers=1,
                seed=seed,training=training,inputs_sha256=array_hash(y),repeats=records)


def main(path):
    out=dict(versions=versions(),sources={p:digest(ROOT/p) for p in ['timing.py','trajectories.py',
             '../ordinary-inference/designs.py','../afni-reml/calibrated/study.py']},
             os=platform.platform(),arch=platform.machine(),python=platform.python_version(),
             threads={k:os.environ[k] for k in THREADS},studies=[])
    for i in range(len(CASES)):
        call=subprocess.run([sys.executable,str(Path(__file__).resolve()),'child',str(i)],
                            stdout=subprocess.PIPE,text=True,check=True)
        out['studies'].append(json.loads(call.stdout))
        print(CASES[i],'completed',flush=True)
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='child':
        print(json.dumps(run(int(sys.argv[2])),allow_nan=False))
    else:
        main(Path(sys.argv[1]))
