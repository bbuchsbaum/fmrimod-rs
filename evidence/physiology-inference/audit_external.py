"""Check released staging pins, reproduce rank tests directly and recompute paired summaries."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from transfer import TASKS, ROOT, digest, design, design_info, array_hash, supported


def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-11,atol=1.e-11)


def spectral_peak(signal,fs,lo,hi):
    # Direct, overlapping, tapered periodograms. Welch's median bias
    # factor is constant across bins and cancels in the threshold.
    good=np.isfinite(signal)
    if good.mean()<.95 or len(signal)<fs*160:
        return None
    a=np.arange(len(signal))
    y=np.interp(a,a[good],signal[good])
    if y.std()<1.e-12:
        return None
    n=int(fs*80)
    chunks=np.lib.stride_tricks.sliding_window_view(y,n)[::n//2]
    spectra=np.fft.rfft((chunks-chunks.mean(axis=1,keepdims=True))*np.hanning(n+1)[:-1])
    p=np.median(abs(spectra)**2,axis=0)
    hz=np.fft.rfftfreq(n,1./fs)
    allowed=(hz>=lo)&(hz<=hi)
    peak=np.argmax(p[allowed])
    if p[allowed][peak]<=0 or p[allowed][peak]<3*np.median(p[allowed]):
        return None
    return hz[allowed][peak]


def recording(folder,item,visit):
    paths={}
    for label in ['meta','phys']:
        key=label+str(visit)
        path=folder/(item['subject']+'-'+key)
        assert digest(path)==item['files'][key]['sha256']
        paths[label]=path
    meta=json.loads(paths['meta'].read_text())
    with gzip.open(paths['phys'],'rt') as fh:
        raw=np.genfromtxt(fh,delimiter='\t',missing_values='n/a',filling_values=np.nan)
    return [spectral_peak(raw[:,meta['Columns'].index(label)],meta['SamplingFrequency'],lo,hi)
            for label,lo,hi in [('respiratory',.12,.45),('cardiac',.65,1.8)]]


def check_scans(record,entry,inputs,binary):
    # Independent mask in mm from the six original motion traces.
    motion=inputs['motion']
    disp=motion*np.array([np.pi*50/180]*3+[1.]*3)
    good=np.r_[False,np.linalg.norm(np.diff(disp,axis=0),ord=1,axis=1)<=.5]
    good[:4]=False
    rows=np.flatnonzero(good)
    np.testing.assert_array_equal(rows,inputs['rows'])
    assert len(rows)==entry['retained']==record['retained']
    assert len(np.unique(inputs['xyz'],axis=0))==256
    task=record['task']
    index=entry['index']
    g,trials=design(entry,motion,rows,task)
    assert record['geometry']==design_info(g) and record['task_hash']==array_hash(trials)
    assert record['directional']['binary_sha256']==binary and record['directional']['residual_df']==g.d
    y=inputs['y'][rows].astype(float)
    avg=y.mean(axis=0)
    y=100.*(y-avg)/avg
    ok=(abs(avg)>1.e-10)&supported(g,y)
    assert record['slots']==array_hash(ok) and record['valid']==int(ok.sum())
    pair=np.column_stack([y[:,ok],y[:,ok]+.5*g.x[:,[-1]]])
    assert record['input_hash']==array_hash(pair)
    assert record['fallback']==[f is None for f in entry['first']]
    equal([record['frequencies'][k] for k in ['breath','heart']],
          [v if v is not None else fallback for v,fallback in zip(entry['first'],[.30,1.])])
    for k,prep in record['preparations'].items():
        assert prep['seed']==[4620023,index,TASKS.index(task)]
        assert prep['mode']==('population' if k=='population' else 'fixed')
        assert prep['optimizer']['success'] and prep['scale']>=1.
    for m in record['methods'].values():
        assert m['attempts']==256 and m['available']==ok.sum()
        assert m['included']==array_hash(np.ones(ok.sum(),dtype=bool))
        equal([m['change'],m['delivery']],[m['injected']-m['rejection'],m['available']/m['attempts']])
        assert m['width']>0 and max(m['increment_error'],m['width_error'])<=2.e-8
        for field in ['rejection','injected']:
            count=m[field]*ok.sum()
            assert count.is_integer() and 0<=count<=ok.sum()
    if task=='randomized':
        # Compare the realized predictor with 1,999 alternatives directly at
        # zero, independently of endpoint inversion and studentization.
        u=np.linalg.svd(g.x[:,:-1],full_matrices=False)[0]
        z=trials-u@(u.T@trials)
        scores=np.abs((z/np.linalg.norm(z,axis=0)).T@pair)
        rejected=np.count_nonzero(scores>=scores[0],axis=0)<=100
        m=record['methods']['assignment']
        equal(rejected.reshape(2,-1).mean(axis=1),[m['rejection'],m['injected']])


def check_means(rows,summary):
    n=len(rows)
    assert n==summary['subjects'] and summary['excluded']==0
    idx=np.random.default_rng(4620022).integers(0,n,(10000,n))
    # Frequency weights instead of copying the rows for each bootstrap.
    weights=np.array([np.bincount(b,minlength=n) for b in idx])/n
    def match(ref,x):
        equal(ref['mean'],x.mean())
        equal(ref['interval'],np.percentile(weights@x,[2.5,97.5]))
    keys={'fixed','population','informed','directional','old_hull'}
    if rows[0]['task']=='randomized':
        keys.add('assignment')
    assert all(set(row['methods'])==keys for row in rows)
    assert set(summary['methods'])==keys and set(summary['paired_vs_fixed'])==keys-{'fixed'}
    result={}
    for k in keys:
        fits=[r['methods'][k] for r in rows]
        ref=summary['methods'][k]
        assert ref['available']==sum(m['available'] for m in fits)
        assert ref['attempts']==n*256
        equal(ref['max_shift_error'],max(m['increment_error'] for m in fits))
        equal(ref['max_width_error'],max(m['width_error'] for m in fits))
        for field in ['delivery','rejection','injected','change','mean_effect','width']:
            v=np.array([m[field] for m in fits])
            match(ref[field],v)
            if k!='fixed':
                fixed=np.array([r['methods']['fixed'][field] for r in rows])
                match(summary['paired_vs_fixed'][k][field],v-fixed)
        result[k]=ref['available']
    return result


def audit(file,folder):
    data=json.loads(file.read_text())
    for k,v in data['sources']['files'].items():
        assert digest(ROOT/k)==v,k
    manifest=json.loads((ROOT/'results/staged.json').read_text())
    sample=ROOT/'results/sample.json'
    assert digest(sample)==manifest['source']
    records=manifest['records']
    chosen=json.loads(sample.read_text())['chosen']
    assert len(records)==len(chosen)==len(data['records'])==32
    assert len({v['subject'] for v in chosen})==32
    for i,(pair,entry,subject) in enumerate(zip(data['records'],records,chosen)):
        assert entry['index']==i and entry['subject']==subject['subject']
        assert [r['task'] for r in pair]==TASKS and all(r['index']==i for r in pair)
        assert all('excluded' not in r for r in pair)
        for j,key in enumerate(['first','second'],1):
            for found,saved in zip(recording(folder,subject,j),entry[key]):
                if found is None or saved is None:
                    assert found is saved
                else:
                    equal(found,saved)
        with np.load(folder/(entry['subject']+'.npz'),allow_pickle=False) as npz:
            arrays={k:npz[k] for k in npz.files}
        assert {k:sha256(v.tobytes()).hexdigest() for k,v in arrays.items()}==entry['arrays']
        for r in pair:
            check_scans(r,entry,arrays,data['sources']['binary'])
    for j,key in enumerate(['breath','heart']):
        x=np.array([[r['first'][j],r['second'][j]] for r in records],dtype=float)
        saved=data['transfer'][key]
        equal(np.isfinite(x).sum(axis=0),[saved['first'],saved['second']])
        x=x[np.isfinite(x).all(axis=1)]
        assert len(x)==saved['paired']
        sr=1./3.
        alias=abs((x+sr/2.)%sr-sr/2.)
        changes=np.column_stack([abs(np.diff(v,axis=1)) for v in [x,alias]])
        equal(np.percentile(changes,[50,90],axis=0),
              [saved['raw_and_aliased_median'],saved['raw_and_aliased_q90']])
    available={task:check_means([pair[j] for pair in data['records']],data['summary'][task])
               for j,task in enumerate(TASKS)}
    all_fits=[m for pair in data['records'] for r in pair for m in r['methods'].values()]
    return dict(input=digest(file),auditor=digest(Path(__file__)),participants=len(records),
                spectral_checks=4*len(records),available=available,
                rank_tests=2*available['randomized']['assignment'],bootstrap_resamples=10000,
                max_shift_error=max(m['increment_error'] for m in all_fits),
                max_width_error=max(m['width_error'] for m in all_fits))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('do not disable assertions')
    report=audit(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
