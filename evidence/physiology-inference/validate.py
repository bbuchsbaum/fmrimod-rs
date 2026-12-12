"""Run all frozen simulations. Each design is independently restartable."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import nct

from panel import CELLS, COMPONENTS, PRIMARY, CONTROLS, BLOCK, M, BANKS, MODES, DESIGNS
from trajectories import task
from physical import ROOT, Fit, Library, LAWS
from interval import Prepared, specification
from confirm import proportion
from receipts import (packed, array_hash, design_info, sources, checkpoint, execute, interval,
                      envelope, directional, prepare_timed)

SOURCES=['validate.py','panel.py','trajectories.py']
Z=1.959963984540054


def safe(e,lo,hi,se):
    ok=np.isfinite(e)&np.isfinite(lo)&np.isfinite(hi)&(hi>lo)
    if se is not None:
        ok &= np.isfinite(se)&(se>0)
    return ok


def pair(mean,values):
    err=Z*float(np.std(values,ddof=1))/np.sqrt(len(values))
    return dict(value=float(mean),interval=[float(mean-err),float(mean+err)])


def metrics(result,reference,unit,absolute=None):
    e,lo,hi,se=result
    _,a,b,_=reference
    ok=safe(*result)
    n=len(e)
    m=int(ok.sum())
    failure=proportion(n-m,n)
    out=dict(attempts=n,success=m,failure=failure,joint=0.,coverage_pass=False,se_pass=False,
             precision_pass=False,passes=False)
    if m<2:
        return out
    covered=(lo<=0)&(hi>=0)
    hits=int(np.count_nonzero(ok&covered))
    coverage=proportion(hits,m)
    sd=float(e[ok].std(ddof=1))
    ratio=float(se[ok].mean()/sd) if se is not None else None
    passed=bool(coverage['wilson'][0]>=.93 and coverage['wilson'][1]<=.97 and failure['wilson'][1]<=.01)
    common=ok&safe(*reference)
    k=int(common.sum())
    assert k>=2
    width=(hi-lo)[common]
    ref=(b-a)[common]
    r=width.mean()/ref.mean()
    sizes={'1':unit,'2.8':2.8*unit,'4':4.*unit}
    if absolute is not None:
        sizes['absolute']=absolute
    power={}
    for key,x in sizes.items():
        hit=(lo+x>0)|(hi+x<0)
        oracle=(a+x>0)|(b+x<0)
        loss=oracle[common].astype(float)-hit[common]
        power[key]=dict(rejection=proportion(int(np.count_nonzero(hit&ok)),m),
                        loss=pair(loss.mean(),loss))
    width_ratio=pair(r,(width-r*ref)/ref.mean())
    narrow=bool(width_ratio['interval'][1]<=1.25 and power['2.8']['loss']['interval'][1]<=.10)
    out.update(coverage=coverage,joint=hits/n,conditional_misses=m-hits,bias=float(e[ok].mean()),sd=sd,
               mean_se=None if se is None else float(se[ok].mean()),se_ratio=ratio,
               mean_width=float((hi-lo)[ok].mean()),median_width=float(np.median((hi-lo)[ok])),
               relative_width=width_ratio,paired=k,power=power,coverage_pass=passed,
               se_pass=bool(passed and ratio is not None and .95<=ratio<=1.05),precision_pass=narrow)
    return out


def draws(g,v,seed):
    l=np.linalg.cholesky(v)
    y=np.empty((g.n,M))
    rng=np.random.default_rng(seed)
    for start in range(0,M,BLOCK):
        part=y[:,start:start+BLOCK]
        part[:]=l@rng.normal(size=part.shape)
    return y


def study(index):
    name=DESIGNS[index]
    g=task(name)
    methods={}
    prep={}
    for kind in MODES[name]:
        for bank in (BANKS if kind=='fixed' else [0]):
            seed=[4620002,index,bank]
            key=kind if bank==0 else kind+str(bank)
            methods[key],prep[key]=prepare_timed(g,seed,kind)
            print(name,key,'prepared',round(prep[key]['seconds'],2),flush=True)
    if name in PRIMARY:
        hulls={'old_hull':Library(g,LAWS),'fixed_hull':methods['fixed'].model.library}
    results={}
    original=task('white')
    abs_shift=2.8*Fit(original,original.cov('long')).unit
    for j,label in enumerate(CELLS[name]):
        seed=[4620001,index,j]
        v=g.cov(COMPONENTS[label])
        f=Fit(g,v)
        y=draws(g,v,seed)
        e,s=f.evaluate(y)
        reference=(e,e-g.student*s,e+g.student*s,s)
        same=abs_shift if label=='slow40' and name in ('white','faster','event','repeat4','repeat8') else None
        known=metrics(reference,reference,f.unit,same)
        record=dict(seed=seed,truth=COMPONENTS[label],input_sha256=array_hash(y),unit=float(f.unit),
                    covariance_sha256=array_hash(v),absolute_effect=same,methods={'known':known})
        def add(key,answer):
            record['methods'][key]=metrics(answer,reference,f.unit,same)
        for key,model in methods.items():
            add(key,interval(model,y))
        if name in PRIMARY and label in [PRIMARY[name],*CONTROLS]:
            for key,lib in hulls.items():
                add(key,envelope(lib,y))
            actual,meta=directional(g,y,[4620003,index])
            record['directional']=meta
            add('directional',actual)
        for k,item in record['methods'].items():
            item['passes']=bool(known['coverage_pass'] and item['coverage_pass'] and item['precision_pass'])
            item['se_pass']=bool(known['coverage_pass'] and item['se_pass'])
        record['both_banks']=all(record['methods'][k]['passes'] for k in ('fixed','fixed1'))
        results[label]=record
        print(name,label,'completed',j+1,'of',len(CELLS[name]),flush=True)
        del y
    exact=nct.sf(g.student,g.d,2.8)+nct.cdf(-g.student,g.d,2.8)
    return dict(name=name,geometry=design_info(g),preparation=prep,results=results,
                exact_power=float(exact))


def job(args):
    folder,index,src=args
    return checkpoint(folder,DESIGNS[index],src,lambda:study(index))


def main(folder,n):
    src=sources(SOURCES)
    order=[1,5,0,2,4,7,3,6]
    assert sorted(order)==list(range(len(DESIGNS)))
    jobs=[(folder,i,src) for i in order]
    records=execute(folder,job,jobs,n)
    results={r['name']:r for r in records}
    output=dict(sources=src,workers=n,m=M,panel=results)
    (folder/'simulations.json').write_bytes(packed(output)+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
