"""Fresh sensitivity experiment. One common fit and nested calibration support."""
from pathlib import Path
import sys
import numpy as np

from bands import FrequencyBands
from interval import Prepared
from trajectories import task
from panel import COMPONENTS
from physical import Fit,line,pulse,slow
from receipts import (packed,array_hash,design_info,sources,checkpoint,execute,interval)
from validate import metrics,draws

NAMES=['white','respiratory','cardiac']
TRUTHS=[
    'long','resp','alias',(0.,0.),(.4,0.),
    line(.33,.2751),line(.18,.2943),line(.37,.2437),line(.30,.3303),
    pulse(.27,.9973),pulse(.21,1.0341),pulse(.28,.9509),pulse(.25,1.0797),
    line(.40,.236),line(.40,.336),pulse(.30,.941),pulse(.30,1.091),
    line(.32,.364),pulse(.27,1.123),COMPONENTS['combined'],'persistent_white',slow(.60,2.75,50.)]
SOURCES=['panel.py','trajectories.py','validate.py','BANDS.md','bands.py','band_study.py']


def study(i):
    name=NAMES[i]
    g=task(name)
    def log(*args):
        print(name,*args,flush=True)
    bands=FrequencyBands(g,[4620040,i],progress=log)
    fixed=Prepared(g,[4620042,i])
    levels=bands.receipt['levels']
    results=[]
    for j,label in enumerate(TRUTHS):
        seed=[4620041,i,j]
        v=g.cov(label)
        y=draws(g,v,seed)
        o=Fit(g,v)
        e,s=o.evaluate(y)
        ref=(e,e-g.student*s,e+g.student*s,s)
        known=metrics(ref,ref,o.unit)
        fits={'known':known,'fixed':metrics(interval(fixed,y),ref,o.unit)}
        point,lo,hi,se=interval(bands,y)
        previous=0.
        for k in ['discrete','typical','wide']:
            factor=levels[k]['multiplier']/bands.model.scale
            assert previous<=factor<=1.
            previous=factor
            h=(hi-lo)*(.5*factor)
            fits[k]=metrics((point,point-h,point+h,se),ref,o.unit)
        for row in fits.values():
            row['passes']=bool(row['coverage_pass'] and row['precision_pass'] and known['coverage_pass'])
            row['se_pass']=bool(row['se_pass'] and known['coverage_pass'])
        results.append(dict(index=j,seed=seed,truth=label,unit=float(o.unit),input_sha256=array_hash(y),
                            covariance_sha256=array_hash(v),methods=fits))
        del y
        log('completed',j+1,'of',len(TRUTHS))
    return dict(name=name,geometry=design_info(g),preparation=bands.receipt,
                fixed=fixed.receipt,results=results)


def job(args):
    folder,i,src=args
    return checkpoint(folder,NAMES[i],src,lambda:study(i))


def main(folder,n):
    src=sources(SOURCES)
    records=execute(folder,job,[(folder,i,src) for i in range(3)],n)
    result=dict(sources=src,workers=n,panel={r['name']:r for r in records})
    (folder/'bands.json').write_bytes(packed(result)+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
