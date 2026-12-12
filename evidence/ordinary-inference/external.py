"""External diagnostics, with subjects rather than voxels as clusters."""
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import stdtrit

from assignment import invert
from confirm import digest_table
from designs import hrf, stimulus
from diagnose import digest
from runner import DEFAULT, ROOT, run, sha
from pivots import search
from spatial_screen import likelihood

TASKS=['block','slow','randomized']
BART=['pumps_demean','control_pumps_demean','cash_demean','explode_demean']
N=256


def load(root,s,entry):
    if 'missing' in entry: return None
    with np.load(root/(s+'.npz'),allow_pickle=False) as f:
        data={k:f[k] for k in f}
    assert {k:sha(v.tobytes()) for k,v in data.items()}==entry['staged_sha256']
    return data


def scale(data):
    # time by center by neighbor. Column 0 within each patch is the target.
    y=np.asarray(data,dtype=float).transpose(2,0,1)
    avg=y.mean(axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):
        return 100.*(y-avg)/avg


def nuisance(z):
    scale=z.std(axis=0)
    if np.any(scale<1.e-14) or not np.isfinite(scale).all(): return None
    return np.column_stack((np.ones(len(z)),(z-z.mean(axis=0))/scale))


def pseudo(n,tr,index,task):
    rng=np.random.default_rng([3602121,index,TASKS.index(task)])
    if task=='randomized':
        # A two-condition difference at fixed onsets. Independent order
        # within each adjacent pair. Include the pair sum in every design.
        times=np.arange(8.,n*tr-12.,4.)
        times=times[:len(times)//2*2]
        events=np.eye(n)[:,np.rint(times/tr).astype(int)]
        h=hrf(tr)
        effects=np.column_stack([np.convolve(v,h)[:n] for v in events.T])
        signs=rng.choice([-1.,1.],size=(len(times)//2,2000))
        x=.5*(effects[:,::2]-effects[:,1::2])@signs
        return x,effects.sum(axis=1)
    if task=='block':
        on=((np.arange(n)*tr+rng.uniform(0,40))%40<20).astype(float)
    else: on=stimulus('slow',tr,n,rng)
    x=np.convolve(on,hrf(tr))[:n]
    return (x/np.max(abs(x)))[:,None],None


def measure(e,lo,hi):
    ok=np.isfinite(e)&np.isfinite(lo)&np.isfinite(hi)
    reject=(lo>0)|(hi<0)
    injection=(lo+.5>0)|(hi+.5<0)
    result=dict(available=int(ok.sum()),attempts=N,delivery=float(ok.sum()/N))
    if ok.any():
        result.update(rejection=float(reject[ok].mean()),injected=float(injection[ok].mean()),
                      width=float((hi-lo)[ok].mean()),mean_effect=float(e[ok].mean()))
    return result


def valid_design(x):
    if x is None or len(x)-x.shape[1]<30:
        return 'insufficient support'
    if not np.isfinite(x).all() or np.linalg.matrix_rank(x)!=x.shape[1]:
        return 'nonfinite or deficient rank'
    return None


def rest(d,index,entry,task):
    n=entry['runs'][0]['scans']
    tr=entry['runs'][0]['tr']
    fd=d['fd0']
    keep=(np.arange(n)>=4)&np.isfinite(fd)&(fd<=.5)
    rows=np.flatnonzero(keep)
    out=dict(task=task,index=index,retained=len(rows))
    if len(rows)<30:
        return dict(out,excluded='insufficient support')
    y=scale(d['y0'][:,:,keep])
    spec=dict(rows=rows.tolist(),lengths=[n])
    drift=np.column_stack([np.cos(np.pi*k*(np.arange(n)+.5)/n) for k in range(1,1+int(n*tr/128))])
    trial,common=pseudo(n,tr,index,task)
    z=np.column_stack([drift,d['motion0'],d['compcor']])
    if common is not None: z=np.column_stack([z,common])
    z=nuisance(z[keep])
    if z is None: return dict(out,excluded='invalid nuisance')
    x=np.column_stack((z,trial[keep,0]))
    problem=valid_design(x)
    if problem: return dict(out,excluded=problem)
    c=np.eye(x.shape[1])[-1]
    target=y[:,:,0]
    injected=target+.5*x[:,[-1]]
    noise=np.random.default_rng([3602122,index,TASKS.index(task)]).normal(size=(len(rows),2048))
    fit,meta=run(x,c,spec,noise,np.column_stack((target,injected)),workers=4,cache=64<<20)
    r1,r2=fit[:N],fit[N:]
    ok=np.isfinite(r1[:,0])
    assert np.array_equal(ok,np.isfinite(r2[:,0]))
    assert ok.any() and meta['residual_df']==len(rows)-len(c)
    np.testing.assert_array_equal(r1[ok,6:],r2[ok,6:])
    np.testing.assert_allclose(r2[ok,0]-r1[ok,0],.5,atol=2.e-8,rtol=1.e-8)
    np.testing.assert_allclose(r2[ok,1:6],r1[ok,1:6],atol=2.e-8,rtol=1.e-8)
    e=r1[:,0]
    df=meta['residual_df']
    conditional=r1[:,1]*stdtrit(df,.975)
    methods={'conditional':measure(e,e-conditional,e+conditional),
             'directional':measure(e,e-r1[:,3],e+r1[:,3])}
    out.update(df=df,receipt=digest_table(meta),methods=methods,
               increment_error=float(abs(r2[ok,0]-r1[ok,0]-.5).max()),
               width_error=float(abs(r2[ok,3]-r1[ok,3]).max()),
               upper_ar=int((r1[:,6]==.99).sum()))
    # Pooled restricted likelihood on all thirteen observed columns in
    # each patch. It estimates a common correlation, with separate scales.
    support=np.isfinite(y).all(axis=(0,2))&(y.std(axis=0).min(axis=1)>1.e-10)
    if support.any():
        scores,est,se=likelihood(x,spec,y[:,support],search(),c)
        win=scores.sum(axis=2).argmax(axis=0)
        pos=(win,np.arange(support.sum()))
        point=est[pos]
        radius=se[pos]*stdtrit(df,.975)
        methods['local']=measure(point,point-radius,point+radius)
    if task=='randomized':
        # Compare all methods on exactly the same realized labels.
        finite=np.isfinite(target).all(axis=0)
        est,lo,hi,ties=invert(z,trial[keep],target[:,finite])
        methods['assignment']=measure(est,lo,hi)
        out['assignment_ties']=ties
    print(index,task,len(rows),{k:round(r.get('rejection',-1),3) for k,r in methods.items()},flush=True)
    return out


def bart(d,index,entry):
    pair=[]
    details=[]
    for runid in (1,2):
        n,tr=[entry['runs'][runid-1][k] for k in ('scans','tr')]
        fd=d['fd'+str(runid)]
        keep=np.isfinite(fd)&(fd<=.5)
        keep[[0,1,n//2,n//2+1,n-2,n-1]]=False
        rows=np.flatnonzero(keep)
        signals=np.zeros((n,4))
        for event in csv.DictReader(io.StringIO(str(d['events'+str(runid)])),delimiter='\t'):
            if event['trial_type'] not in BART: continue
            t=np.arange(n)*tr-float(event['onset'])
            u=np.where((0<=t)&(t<=24),t,0.)
            signals[:,BART.index(event['trial_type'])]+=np.exp(-u)*(u**5/120-u**15/(6*1307674368000))
        x=np.column_stack([signals,np.ones(n),np.linspace(-1.,1.,n),d['motion'+str(runid)]])[keep]
        c=np.array([1.,-1.]+[0.]*10)
        problem=valid_design(x)
        if problem: return dict(index=index,excluded=problem,run=runid)
        y=scale(d['y'+str(runid)][:,:,keep])[:,:,0]
        z=np.random.default_rng([3602123,index,runid]).normal(size=(len(rows),2048))
        res,meta=run(x,c,dict(rows=rows.tolist(),lengths=[n]),z,y,workers=4,cache=64<<20)
        details.append(dict(run=runid,retained=len(rows),receipt=digest_table(meta)))
        pair.append(res)
    a,b=pair
    both=np.isfinite(a[:,0])&np.isfinite(b[:,0])
    a,b=a[both],b[both]
    diff=a[:,0]-b[:,0]
    print('bart',index,len(a),flush=True)
    return dict(index=index,runs=details,paired=int(both.sum()),attempted=N,
                effects=[float(r[:,0].mean()) for r in (a,b)],
                absolute_difference=float(abs(diff).mean()),signed_difference=float(diff.mean()),
                sign_agreement=float((np.sign(a[:,0])==np.sign(b[:,0])).mean()),
                directional_widths=[float(2*r[:,3].mean()) for r in (a,b)],
                conditional_widths=[float(2*r[:,1].mean()*stdtrit(details[i]['receipt']['residual_df'],.975))
                                    for i,r in enumerate((a,b))],
                mean_absolute_standardized_difference={law:float(np.mean(abs(diff)/np.hypot(a[:,j],b[:,j])))
                        for j,law in [(1,'conditional'),(2,'directional')]})


def aggregate(records):
    summary={}
    for task in TASKS:
        all_items=[r for entry in records for r in entry if r.get('task')==task]
        items=[r for r in all_items if 'excluded' not in r]
        if not items:
            summary[task]=dict(excluded=len(all_items))
            continue
        methods=['conditional','directional','local']
        if task=='randomized': methods+=['assignment']
        boot=np.random.default_rng(3602120).integers(0,len(items),size=(10000,len(items)))
        def ci(x):
            x=np.asarray(x)
            return dict(mean=float(np.mean(x)),interval=np.quantile(x[boot].mean(axis=1),[.025,.975]).tolist())
        rep=dict(subjects=len(items),excluded=len(all_items)-len(items),methods={},paired={})
        for name in methods:
            sel=[r['methods'][name] for r in items]
            rep['methods'][name]={k:ci([s[k] for s in sel])
                for k in ('delivery','rejection','injected','width','mean_effect')}
            if name!='directional':
                rep['paired'][name]={k:ci([r['methods']['directional'][k]-r['methods'][name][k] for r in items])
                    for k in ('rejection','injected','width')}
        summary[task]=rep
    return summary


if __name__=='__main__':
    root=Path(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    sources=json.loads((ROOT/'results/sources.json').read_text())
    ids=sources['rest']+['sub-01','sub-02','sub-03']
    inputs=['external.py','assignment.py','runner.py','confirm.py','designs.py','CONFIRMATION.md',
            'results/sources.json','spatial_screen.py','pivots.py']
    hashes={path:digest(ROOT/path) for path in inputs}
    hashes['binary']=digest(DEFAULT)
    records=[]
    for i,s in enumerate(ids):
        checkpoint=out/(str(i)+'.json')
        if checkpoint.exists():
            info=json.loads(checkpoint.read_text())
            assert info['hashes']==hashes
            record=info['record']
        else:
            entry=sources['records'][s]
            d=load(root,s,entry)
            if d is None:
                record=[dict(index=i,task=task,excluded='absent from source') for task in TASKS]
            elif i<24:
                record=[rest(d,i,entry,task) for task in TASKS]
            else: record=bart(d,i-24,entry)
            tmp=checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(hashes=hashes,record=record),allow_nan=False)+'\n')
            tmp.replace(checkpoint)
        records.append(record)
    result=dict(hashes=hashes,aggregate=aggregate(records[:24]),rest=records[:24],bart=records[24:])
    (out/'external.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
