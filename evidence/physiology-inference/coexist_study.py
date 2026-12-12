"""Independent check of joint components on five designs."""
from pathlib import Path
import json
import sys

import numpy as np

from coexist import box,combined,Simultaneous,ALLOWANCE,MAXIMA
from physical import Fit,ROOT,digest
from interval import Prepared
from panel import COMPONENTS
from trajectories import task
from receipts import sources,packed,execute,checkpoint,interval,array_hash,design_info
from validate import draws,metrics

NAMES=['white','faster','event','cardiac','respiratory']
SOURCES=['bands.py','BANDS.md','coexist.py','coexist_study.py','JOINT.md','panel.py',
         'validate.py','trajectories.py']
TRUTHS=['long','resp','alias',(0.,0.),(.4,0.),(.95,0.)]
TRUTHS.extend(combined(*coords) for coords in [
    (.25,.50,.35),(.125,.25,.175),(.11,.46,.28),(.24,.46,.30),(.04,.10,.23),
    (.22,.09,.06),(.08,.38,.07),(.14,.12,.34)])
TRUTHS.extend(COMPONENTS[key] for key in ['combined','combined2','white_slow','white_both'])
TRUTHS.extend(combined(.11,.46,.28,f,h) for f,h in [(.274,1.039),(.236,.941),(.336,1.091)])
TRUTHS.extend([combined(.40,.50,.35),COMPONENTS['shift_short']])


def verify():
    from checks import fixture,close
    g=fixture()
    base,axes,parts=box(g)
    worst=0.
    err=0.
    checks=0
    rng=np.random.default_rng([4610039,0])
    for i,part in enumerate(parts):
        ticks=part['points']
        assert ticks[0]==0. and ticks[-1]==MAXIMA[i] and min(np.diff(ticks))>0.
        for a,b,m in zip(ticks,ticks[1:],part['margins']):
            for frac in [0.,.3,1.]:
                point=rng.uniform(size=3)*MAXIMA if frac>0 else np.zeros(3)
                point[i]=a+frac*(b-a)
                v=base+sum(w*extra for w,extra in zip(point,axes))
                err=max(err,close(v/(1.+sum(point)),g.cov(combined(*point)),5.e-13))
                d=np.linalg.solve(v,(b-a)*axes[i])
                k=np.sqrt(.5*np.trace(d@d)**2+np.trace(d@d@d@d))
                actual=np.sqrt(.05*.95)*k/8
                assert actual<=m+1.e-12 and actual<ALLOWANCE
                if frac==0: close(actual,m,1.e-12)
                worst=max(worst,actual)
                checks+=1
    return dict(checks=checks,covariance_error=err,maximum=worst,budget=ALLOWANCE,
                sources={s:digest(ROOT/s) for s in SOURCES+['checks.py']})


def study(i):
    name=NAMES[i]
    g=task(name)
    def log(*args):
        print(name,*args,flush=True)
    fit=Simultaneous(g,[4620060,i],progress=log)
    fixed=Prepared(g,[4620062,i])
    factor=fit.receipt['lattice']['multiplier']/fit.model.scale
    assert 0.<factor<=1.
    results=[]
    for j,law in enumerate(TRUTHS):
        seed=[4620061,i,j]
        v=g.cov(law)
        f=Fit(g,v)
        y=draws(g,v,seed)
        e,s=f.evaluate(y)
        ref=e,e-g.student*s,e+g.student*s,s
        known=metrics(ref,ref,f.unit)
        both=interval(fit,y)
        point,lo,hi,se=both
        h=(hi-lo)*(.5*factor)
        fitted=dict(known=known,fixed=metrics(interval(fixed,y),ref,f.unit),
                    lattice=metrics((point,point-h,point+h,se),ref,f.unit),
                    continuous=metrics(both,ref,f.unit))
        for item in fitted.values():
            item['passes']=bool(item['coverage_pass'] and item['precision_pass'] and known['coverage_pass'])
            item['se_pass']=bool(item['se_pass'] and known['coverage_pass'])
        results.append(dict(index=j,seed=seed,truth=law,input_sha256=array_hash(y),
                            covariance_sha256=array_hash(v),unit=float(f.unit),methods=fitted))
        del y
        log('completed',j+1,'of',len(TRUTHS))
    return dict(name=name,geometry=design_info(g),preparation=fit.receipt,
                fixed=fixed.receipt,results=results)


def job(params):
    folder,i,src=params
    return checkpoint(folder,NAMES[i],src,lambda:study(i))


def main(folder,n):
    src=sources(SOURCES)
    jobs=[(folder,i,src) for i in (4,3,0,1,2)]
    records=execute(folder,job,jobs,n)
    (folder/'joint.json').write_bytes(packed(dict(sources=src,workers=n,panel={r['name']:r for r in records}))+b'\n')


if __name__=='__main__':
    if sys.argv[1]=='check':
        result=verify()
        Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['checks'],result['covariance_error'],result['maximum'])
    else:
        main(Path(sys.argv[1]),int(sys.argv[2]))
