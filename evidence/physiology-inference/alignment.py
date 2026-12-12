"""Fresh design-dependent grid study. Resume by preparation, not by selecting favorable results."""
from pathlib import Path
import json
import sys

import numpy as np

from task_bands import DesignBands
from bands import FrequencyBands,GRID
from interval import Prepared,geometry
from physical import ROOT,Fit,Library,digest,pulse
from protection import Protected
from band_study import TRUTHS
from trajectories import task
from designs import hrf,covariates,retained
from receipts import sources,checkpoint,execute,packed,array_hash,design_info,interval
from validate import draws,metrics

NAMES=['cardiac','transfer30']
PERIODS=[40.,30.]
OFFSETS=[-.009,-.004,-.002,0.,.002,.004,.009]
MODELS=['uniform','peak0','peak1']
SOURCES=['ALIGNMENT.md','task_bands.py','peaks.py','alignment.py','BANDS.md','bands.py',
         'trajectories.py','panel.py','band_study.py','validate.py']


def design(i):
    if i==0:
        return task('cardiac')
    if i!=1:
        raise ValueError(i)
    n,tr=180,3.
    rng=np.random.default_rng([4620075,0])
    z=covariates(n,tr,'motion',rng)
    rows=retained(n,'scatter',rng)
    rows=rows[rows>=4]
    onset=(tr*np.arange(n)%30.<15.).astype(float)
    reg=np.convolve(onset,hrf(tr))[:n]
    x=np.column_stack((z,reg/np.max(abs(reg))))[rows]
    return geometry(x,np.eye(x.shape[1])[-1],[n],rows,tr)


def laws(i):
    return TRUTHS+[pulse(.30,1.+1./PERIODS[i]+off) for off in OFFSETS]


def verify_peak(g,name,plan):
    # Independent dense GLS from the background precision and a direct
    # covariance at the selected peak and band endpoints.
    build=GRID[name][0]
    z=np.linalg.solve(g.cov(build(0.,0.)),g.x)
    influence=z@np.linalg.solve(g.x.T@z,g.c)
    peak=plan['point']
    v=float(influence@g.cov(build(1.,peak['peak']))@influence)
    np.testing.assert_allclose(v,peak['variance'],atol=1.e-10,rtol=1.e-10)
    candidates=[peak['lo'],peak['hi'],*plan['fit']]
    for f in candidates:
        # The maximizing grid has finite resolution.
        upper=float(influence@g.cov(build(1.,f))@influence)
        assert upper<=v*1.0005
    return abs(v-peak['variance'])


def prep(i,mode):
    g=design(i)
    seed=[4620070,i,int(mode=='peak1')]
    def log(*args):
        print(NAMES[i],mode,*args,flush=True)
    model=(FrequencyBands if mode=='uniform' else DesignBands)(g,seed,progress=log)
    rec=model.receipt
    if mode!='uniform':
        rec['peak_errors']={key:verify_peak(g,key,p) for key,p in rec['plans'].items()}
    return rec


def job(args):
    folder,i,mode,src=args
    key=NAMES[i]+'-'+mode
    return checkpoint(folder,key,src,lambda:prep(i,mode))


class Reload(Prepared):
    def __init__(self,g,record):
        self.g=g
        self.receipt=record
        self.model=Protected(Library(g,record['grid']),np.array(record['critical']),
                             record['levels']['wide']['multiplier'],np.array(record['factors']),record)


def study(i,receipts):
    g=design(i)
    models={k:Reload(g,receipt) for k,receipt in receipts.items()}
    records=[]
    for j,law in enumerate(laws(i)):
        seed=[4620071,i,j]
        v=g.cov(law)
        y=draws(g,v,seed)
        f=Fit(g,v)
        e,s=f.evaluate(y)
        ref=e,e-g.student*s,e+g.student*s,s
        known=metrics(ref,ref,f.unit)
        fitted=dict(known=known)
        for key,m in models.items():
            result=interval(m,y)
            point,lo,hi,se=result
            fitted[key]=metrics(result,ref,f.unit)
            fraction=m.receipt['levels']['discrete']['multiplier']/m.model.scale
            assert 0.<fraction<=1.
            h=(hi-lo)*(.5*fraction)
            fitted[key+'_discrete']=metrics((point,point-h,point+h,se),ref,f.unit)
        for item in fitted.values():
            item['passes']=bool(item['precision_pass'] and item['coverage_pass'] and known['coverage_pass'])
            item['se_pass']=bool(item['se_pass'] and known['coverage_pass'])
        records.append(dict(seed=seed,index=j,truth=law,unit=float(f.unit),methods=fitted,
                            input_sha256=array_hash(y),covariance_sha256=array_hash(v)))
        del y
        print(NAMES[i],'scored',j+1,'of',len(laws(i)),flush=True)
    return dict(name=NAMES[i],geometry=design_info(g),preparation=receipts,results=records)


def main(folder,n):
    src=sources(SOURCES)
    jobs=[(folder,i,key,src) for i in range(2) for key in MODELS]
    receipts=execute(folder,job,jobs,n)
    panel={}
    for i,name in enumerate(NAMES):
        items={key:v for (_,j,key,_),v in zip(jobs,receipts) if j==i}
        panel[name]=checkpoint(folder,name,src,lambda:study(i,items))
    (folder/'alignment.json').write_bytes(packed(dict(sources=src,workers=n,panel=panel))+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
