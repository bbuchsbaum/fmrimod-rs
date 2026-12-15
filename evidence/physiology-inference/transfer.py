"""Paired peripheral measurements and pseudo-tasks. Outcomes never select the method."""
from pathlib import Path
import json
import sys

import numpy as np

# Spawned processes inherit the older study's import path. Load this
# study's pinned staging module by its path before reading any data.
from importlib.util import module_from_spec, spec_from_file_location
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
spec=spec_from_file_location('paired_stage',here/'stage.py')
stage=module_from_spec(spec)
spec.loader.exec_module(stage)
from interval import geometry, supported
from physical import ROOT, Library, LAWS, digest
from assignment import invert
from designs import hrf
from external import nuisance, valid_design
from receipts import (packed, array_hash, design_info, sources, checkpoint, execute,
                      interval, envelope, directional, prepare_timed, compact)

SOURCES=['transfer.py','PUBLIC.md','results/sample.json','results/staged.json','stage.py','fetch.py',
         '../ordinary-inference/assignment.py','../ordinary-inference/external.py']
TASKS=['block','randomized']
N=256


def pseudo(n,tr,index,task):
    rng=np.random.default_rng([4620021,index,TASKS.index(task)])
    if task=='block':
        on=((np.arange(n)*tr+rng.uniform(0,40))%40<20).astype(float)
        x=np.convolve(on,hrf(tr))[:n]
        return (x/np.max(abs(x)))[:,None],None
    if task!='randomized':
        raise ValueError('unknown task')
    times=np.arange(8.,n*tr-12.,4.)
    times=times[:len(times)//2*2]
    events=np.eye(n)[:,np.rint(times/tr).astype(int)]
    h=hrf(tr)
    effects=np.column_stack([np.convolve(v,h)[:n] for v in events.T])
    signs=rng.choice([-1.,1.],size=(len(times)//2,2000))
    x=.5*(effects[:,::2]-effects[:,1::2])@signs
    return x,effects.sum(axis=1)


def measure(fit,k):
    e,lo,hi,_=fit
    assert len(e)==2*k
    valid=np.isfinite(e)&np.isfinite(lo)&np.isfinite(hi)&(hi>lo)
    ok=valid[:k]&valid[k:]
    np.testing.assert_array_equal(valid[:k],valid[k:])
    result=dict(attempts=N,available=int(ok.sum()),delivery=float(ok.sum()/N))
    if not ok.any():
        return result
    coord=np.array([e,lo,hi])
    null=coord[:,:k][:,ok]
    alt=coord[:,k:][:,ok]
    np.testing.assert_allclose(alt-null,.5,rtol=0.,atol=2.e-8)
    w=null[2]-null[1]
    diff=alt[2]-alt[1]-w
    r=(null[1]>0)|(null[2]<0)
    hit=(alt[1]>0)|(alt[2]<0)
    result.update(rejection=float(r.mean()),injected=float(hit.mean()),
                  change=float(hit.mean()-r.mean()),width=float(w.mean()),
                  mean_effect=float(null[0].mean()),increment_error=float(abs(alt-null-.5).max()),
                  width_error=float(abs(diff).max()),included=array_hash(ok))
    return result


def design(entry,motion,rows,task):
    n,tr,index=entry['n'],entry['tr'],entry['index']
    trial,common=pseudo(n,tr,index,task)
    drift=np.column_stack([np.cos(np.pi*k*(np.arange(n)+.5)/n) for k in range(1,1+int(n*tr/128))])
    z=np.column_stack((drift,motion))
    if common is not None:
        z=np.column_stack((z,common))
    if len(rows)<30:
        return 'insufficient support'
    z=nuisance(z[rows])
    if z is None:
        return 'invalid nuisance'
    x=np.column_stack((z,trial[rows,0]))
    problem=valid_design(x)
    if problem:
        return problem
    return geometry(x,np.eye(x.shape[1])[-1],[n],rows,tr),trial[rows]


def one(entry,data,task):
    rows=data['rows']
    index=entry['index']
    k=TASKS.index(task)
    out=dict(index=index,task=task,retained=len(rows))
    design_or_error=design(entry,data['motion'],rows,task)
    if isinstance(design_or_error,str):
        return dict(out,excluded=design_or_error)
    g,trials=design_or_error
    raw=np.asarray(data['y'][rows],dtype=float)
    avg=raw.mean(axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):
        scaled=100.*(raw-avg)/avg
    keep=(np.abs(avg)>1.e-10)&supported(g,scaled)
    if not keep.any():
        return dict(out,excluded='no valid signals')
    y=scaled[:,keep]
    paired=np.column_stack((y,y+.5*g.x[:,[-1]]))
    out.update(geometry=design_info(g),valid=int(keep.sum()),slots=array_hash(keep),task_hash=array_hash(trials),
               input_hash=array_hash(paired),methods={},preparations={})
    def add(key,fit):
        out['methods'][key]=measure(fit,y.shape[1])
    first=entry['first']
    measured=dict(breath=first[0] if first[0] is not None else .30,
                  heart=first[1] if first[1] is not None else 1.)
    out['frequencies']=measured
    out['fallback']=[v is None for v in first]
    # No access to second-session peripheral estimates here.
    for label,mode,extra in [('fixed','fixed',{}),('informed','fixed',measured),('population','population',{})]:
        model,prep=prepare_timed(g,[4620023,index,k],mode,**extra)
        out['preparations'][label]=compact(prep)
        add(label,interval(model,paired))
    add('old_hull',envelope(Library(g,LAWS),paired))
    fit,meta=directional(g,paired,[4620024,index,k])
    add('directional',fit)
    out['directional']=meta
    if task=='randomized':
        e,lo,hi,ties=invert(g.x[:,:-1],trials,paired)
        add('assignment',(e,lo,hi,None))
        out['ties']=ties
    print(index,task,len(rows),'completed',flush=True)
    return out


def analyze(folder,entry):
    assert digest(ROOT/'stage.py')==entry['script']
    with np.load(folder/(entry['subject']+'.npz'),allow_pickle=False) as f:
        data={key:f[key] for key in f.files}
    assert entry['arrays']=={k:stage.sha(a) for k,a in data.items()}
    np.testing.assert_array_equal(data['rows'],np.flatnonzero(stage.frame_mask(data['motion'])))
    assert data['y'].shape==(entry['n'],N) and len(data['rows'])==entry['retained']
    inputs={k:v for k,v in entry.items() if k not in ('second','subject')}
    return [one(inputs,data,task) for task in TASKS]


def job(args):
    folder,dest,record,src=args
    return checkpoint(dest,record['index'],src,lambda:analyze(folder,record))


def transfer(manifest):
    result={}
    for j,key in enumerate(['breath','heart']):
        pairs=[]
        for row in manifest:
            a,b=row['first'][j],row['second'][j]
            if a is None or b is None: continue
            tr=row['tr']
            def alias(f): return abs(f-round(f*tr)/tr)
            pairs.append([abs(a-b),abs(alias(a)-alias(b))])
        result[key]=dict(first=sum(row['first'][j] is not None for row in manifest),
                         second=sum(row['second'][j] is not None for row in manifest),paired=len(pairs),
                         raw_and_aliased_median=np.median(pairs,axis=0).tolist(),
                         raw_and_aliased_q90=np.quantile(pairs,.90,axis=0).tolist())
    return result


def aggregate(records):
    fields=['delivery','rejection','injected','change','width','mean_effect']
    report={}
    for task in TASKS:
        all_rows=[r for rec in records for r in rec if r['task']==task]
        items=[r for r in all_rows if 'excluded' not in r]
        if not items:
            report[task]=dict(excluded=len(all_rows))
            continue
        keys=sorted(items[0]['methods'])
        assert all(sorted(r['methods'])==keys for r in items)
        # Require paired methods on identical eligible locations for interpreting differences.
        assert all(len({v['included'] for v in r['methods'].values()})==1 for r in items)
        boot=np.random.default_rng(4620022).integers(0,len(items),size=(10000,len(items)))
        def ci(values):
            v=np.asarray(values)
            return dict(mean=float(v.mean()),interval=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist())
        ans=dict(subjects=len(items),excluded=len(all_rows)-len(items),methods={},paired_vs_fixed={})
        for key in keys:
            fits=[r['methods'][key] for r in items]
            summary={k:ci([r[k] for r in fits]) for k in fields}
            summary.update(available=sum(r['available'] for r in fits),
                           attempts=N*len(all_rows),max_shift_error=max(r['increment_error'] for r in fits),
                           max_width_error=max(r['width_error'] for r in fits))
            ans['methods'][key]=summary
            if key!='fixed':
                ans['paired_vs_fixed'][key]={k:ci([r['methods'][key][k]-r['methods']['fixed'][k] for r in items])
                                             for k in fields}
        report[task]=ans
    return report


def main(folder,dest,n):
    src=sources(SOURCES)
    import nibabel
    src['nibabel']=nibabel.__version__
    manifest=json.loads(stage.PINS.read_text())
    assert digest(stage.PINS)==digest(folder/'staged.json')
    assert manifest['source']==digest(stage.FROZEN) and manifest['providers']==stage.AFNI
    entries=manifest['records']
    assert [r['index'] for r in entries]==list(range(32))
    records=execute(dest,job,[(folder,dest,r,src) for r in entries],n)
    result=dict(sources=src,workers=n,records=records,transfer=transfer(entries),summary=aggregate(records))
    (dest/'external.json').write_bytes(packed(result)+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
