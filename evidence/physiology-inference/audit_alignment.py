"""Replay the independent task-frequency comparison and check the continuous calibration records."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from audit_tools import same,reproduce,result
from alignment import NAMES,MODELS,design,laws,design_info,ROOT,digest,packed,GRID
from panel import M


def audit_bank(g,i,label,prep):
    assert prep['seed']==[4620070,i,int(label=='peak1')]
    assert (prep['training'],prep['calibration'])==(1536,1024)
    assert prep['optimizer']['success']
    for k in ['critical','factors']:
        assert len(prep[k])==len(prep['grid']) and np.all(np.array(prep[k])>0.)
    largest=0.
    # Direct covariance at every one of the 1,025 original search frequencies,
    # formed from pairwise time differences rather than the grouped autocorrelation.
    if label!='uniform':
        for key,plan in prep['plans'].items():
            shape=GRID[key][0]
            z=np.linalg.solve(g.cov(shape(0.,0.)),g.x)
            influence=z@np.linalg.solve(g.x.T@z,g.c)
            peak=plan['point']
            fs=np.linspace(peak['lo'],peak['hi'],1025)
            variances=np.array([influence@g.cov(shape(1.,f))@influence for f in fs])
            same(peak['peak'],fs[np.argmax(variances)])
            same(peak['variance'],variances.max())
            largest=max(largest,abs(peak['variance']-variances.max()))
            aliases=[abs(f-round(f*g.tr)/g.tr) for f in plan['fit']]
            expected=[] if min(abs(f-peak['peak']) for f in aliases)<=1.e-5 else [peak['peak']]
            same(plan['added'],expected)
    count=len(prep['grid'])+prep['drift'][1]
    previous=1.
    for level in ['discrete','typical','wide']:
        status=prep['levels'][level]
        assert status['amplitude_margin']<.002 and status['multiplier']>=previous
        previous=status['multiplier']
        for name,plan in prep['plans'].items():
            tracks=plan[level]['tracks']
            count+=sum(tr[1] for tr in tracks)
            assert all(tr[2]<=previous for tr in tracks)
            if level=='discrete':
                same([t[0] for t in tracks],plan['fit']+plan.get('added',[]))
                continue
            # The complete physical band must fold into tracked cells.
            width=GRID[name][4 if level=='typical' else 5]
            freq=np.linspace(plan['center']-width,plan['center']+width,10001)
            folded=abs(freq-np.rint(freq*g.tr)/g.tr)
            pts=np.array([t[0] for t in tracks])
            assert pts[0]<=folded.min()+1.e-12 and pts[-1]>=folded.max()-1.e-12
            step=np.diff(pts)
            assert np.all(step>0)
            margin=np.sqrt(.05*.95)*plan['latent']*step.max()**2/8
            same(margin,plan[level]['frequency_margin'])
            assert margin<.002
        assert count==status['nodes']
    return float(largest)


def audit(file):
    data=json.loads(file.read_text())
    for name,expected in data['sources']['files'].items():
        assert digest(ROOT/name)==expected,name
    assert set(data['panel'])==set(NAMES)
    counts=Counter()
    hashes=set()
    peak=error=0.
    for i,name in enumerate(NAMES):
        g=design(i)
        panel=data['panel'][name]
        assert panel['geometry']==design_info(g)
        assert set(panel['preparation'])==set(MODELS)
        for label,m in panel['preparation'].items():
            peak=max(peak,audit_bank(g,i,label,m))
        assert len(panel['results'])==len(laws(i))==29
        for j,(law,row) in enumerate(zip(laws(i),panel['results'])):
            assert row['seed']==[4620071,i,j] and row['index']==j
            assert packed(law)==packed(row['truth']) and row['input_sha256'] not in hashes
            hashes.add(row['input_sha256'])
            fits=row['methods']
            assert set(fits)==set(MODELS)|{k+'_discrete' for k in MODELS}|{'known'}
            error=max(error,reproduce(g,g.cov(law),row))
            counts.update(cells=1,independent_datasets=M,known_failed=int(not fits['known']['coverage_pass']))
            for key,fit in fits.items():
                counts.update(comparisons=1,failed_fits=fit['failure']['count'])
                result(fit,fits['known'])
                if key in MODELS:
                    narrow=fits[key+'_discrete']
                    factors=panel['preparation'][key]['levels']
                    ratio=factors['wide']['multiplier']/factors['discrete']['multiplier']
                    same(fit['mean_width'],narrow['mean_width']*ratio)
                    assert fit['coverage']['count']>=narrow['coverage']['count']
                    for k,value in fit['power'].items():
                        assert value['rejection']['count']<=narrow['power'][k]['rejection']['count']
        print(name,'replayed all cases and fitting peaks',flush=True)
    return dict(panel='alignment',input=digest(file),auditor=digest(Path(__file__)),
                helpers=digest(ROOT/'audit.py'),loader=digest(ROOT/'audit_tools.py'),max_unit_sd_difference=error,
                max_peak_variance_difference=peak,counts=dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('do not disable assertions')
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False)+'\n')
