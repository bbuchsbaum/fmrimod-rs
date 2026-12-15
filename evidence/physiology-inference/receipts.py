"""Shared receipts and comparisons. Prepared intervals remain independent of truths."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
from time import perf_counter

import numpy as np
import scipy
from physical import ROOT, digest, Library, hull, LAWS
from interval import Prepared, specification
from runner import DEFAULT, run, sha
from confirm import digest_table

ORD = '../ordinary-inference/'
BASE = ['interval.py','physical.py','protection.py','optimizer.py','receipts.py',
        'MATH.md','PLAN.md','VALIDATION.md','../afni-reml/reference.py','../afni-reml/calibrated/study.py',
        *[ORD+name+'.py' for name in ('diagnose','broader','finite','designs','runner','confirm','small_sample')],
        '../../crates/fmri-reg/examples/ordinary.rs','../../crates/fmri-reg/src/output/ordinary.rs',
        '../../crates/fmri-reg/src/reml.rs','../../Cargo.lock']
THREADS = ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']


def sources(extra):
    assert __debug__ and all(os.getenv(k)=='1' for k in THREADS), 'set single-thread BLAS and enable checks'
    return dict(files={name:digest(ROOT/name) for name in BASE+list(extra)},
                binary=digest(DEFAULT),python=sys.version.split()[0],numpy=np.__version__,
                scipy=scipy.__version__,threads={k:os.getenv(k) for k in THREADS})


def packed(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False,sort_keys=True).encode()


def array_hash(a):
    return sha(np.ascontiguousarray(a,dtype='<f8').data)


def design_info(g):
    return dict(n=g.n,columns=len(g.c),df=g.d,tr=g.tr,x=array_hash(g.x),contrast=array_hash(g.c),
                retained=sha(packed(g.spec)),runs=g.spec['lengths'],condition=float(np.linalg.cond(g.x)))


def checkpoint(folder,key,inputs,compute):
    file=Path(folder)/(str(key)+'.json')
    if file.exists():
        record=json.loads(file.read_text())
        if record['sources']!=inputs or record['key']!=key:
            raise RuntimeError('changed inputs at '+str(file))
        return record['study']
    result=compute()
    tmp=file.with_suffix('.part')
    tmp.write_bytes(packed(dict(key=key,sources=inputs,study=result))+b'\n')
    tmp.replace(file)
    return result


def execute(directory,func,jobs,n):
    directory.mkdir(exist_ok=True,parents=True)
    if n==1:
        return [func(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(func,jobs))


def interval(model, y):
    fit=model.apply(y)
    return fit.estimate,fit.lower,fit.upper,fit.diagnostic_se


def envelope(lib, y):
    e,s,score=lib.metrics(y)
    lo,hi,_,_=hull(score,e,s,lib.geom.d)
    return (lo+hi)/2,lo,hi,None


def directional(g,y,seed,workers=2):
    z=np.random.default_rng(seed).normal(size=(g.n,2048))
    a,meta=run(g.x,g.c,g.spec,z,y,workers=workers,cache=32<<20)
    assert meta['residual_df']==g.d
    return (a[:,0],a[:,0]-a[:,3],a[:,0]+a[:,3],a[:,2]),digest_table(meta)


def prepare_timed(g,seed,mode,**kwargs):
    start=perf_counter()
    model=Prepared(g,seed,mode,**kwargs)
    return model,dict(model.receipt,seconds=perf_counter()-start)


def compact(prep):
    # Keep design and optimizer diagnostics. Full deterministic details
    # are regenerable from the recorded bank seed and design.
    anchors=prep['anchors']
    risk=np.array([r[1] for r in anchors])
    root=np.array([r[2] for r in anchors])
    return dict(seed=prep['seed'],mode=prep['mode'],nodes=len(anchors),
                fits=len(prep['grid']),scale=prep['scale'],seconds=prep['seconds'],
                paths={k:len(v) for k,v in prep['curves'].items()},
                binding=anchors[int(np.argmax(root))][0],max_initial_risk=float(max(risk)),
                optimizer=prep['optimizer'],receipt_hash=sha(packed({k:v for k,v in prep.items() if k!='seconds'})))
