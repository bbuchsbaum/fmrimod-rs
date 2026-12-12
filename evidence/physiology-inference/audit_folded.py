"""Audit the folded-grid study against dense projections, rank decisions and the single-bank runner."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from audit_tools import result,reproduce,same
from folded_study import (NAMES,PERIODS,design,scenarios,ROOT,design_info,packed,
                          digest,draws,Library,M,METHODS,metrics,Fit,GRID,CENTERS)
from folded_cal import Folded,COUNT,MARGIN,LEVEL
from folded_check import direct
from density import mesh
from physical import slow,tail,multiplier


def cover(g,rec):
    guard=rec['guard']
    assert LEVEL==guard['level']==.048
    assert guard['largest_amplitude_allowance']<.001
    labels,extra=mesh(g,'1.0')
    assert packed(labels)==packed(rec['grid']) and packed(extra)==packed(rec['extra'])
    assert len(guard['scales'])==2 and min(guard['scales'])>=1.
    count=len(labels)+guard['drift'][1]
    assert guard['drift'][2]<MARGIN
    for name,center in CENTERS.items():
        plan=guard['plans'][name]
        build,maximum,tau,_,_,span,amps=GRID[name]
        points=[r[0] for r in plan['tracks']]
        step=np.diff(points)
        assert step.min()>0 and max(r[2] for r in plan['tracks'])<MARGIN
        frequencies=np.linspace(center-span,center+span,10001)
        aliases=abs(frequencies-np.rint(frequencies*g.tr)/g.tr)
        assert aliases.min()>=points[0]-1.e-12 and aliases.max()<=points[-1]+1.e-12
        actual=step.max()**2*np.sqrt(.05*.95)*plan['latent']/8
        same(actual,plan['margin'])
        assert actual<.001
        count+=sum(row[1] for row in plan['tracks'])
        # Independently check the count and endpoints implied by the damping time.
        ticks=int(np.ceil((points[-1]-points[0])*2*np.pi*tau))
        freq=np.linspace(points[0],points[-1],ticks+1)
        assert np.diff(freq).max()<=1./(2*np.pi*tau)+1.e-12
        assert all(build(a,float(f)) in labels for a in amps for f in freq)
        assert all(build(maximum,float(f)) in extra for f in .5*(freq[1:]+freq[:-1]))
    assert count==guard['nodes']


def verify_binding(g,rec,pos):
    guard=rec['guard']
    key=guard['binding'][pos]
    scale=guard['scales'][pos]
    if key is None:
        assert scale==1.
        key=['fit',0]
    _,first,second=np.random.SeedSequence(rec['seed']).spawn(3)
    z0,z1=[np.random.default_rng(x).normal(size=(g.n,COUNT)) for x in [first,second]]
    if key[0]=='fit':
        v=g.cov(rec['grid'][key[1]])
        y=np.linalg.cholesky(v)@z0
    else:
        kind,f,t=key
        if kind=='drift':
            left,right=g.cov(slow(0.)),g.cov(slow(.60))
        else:
            build,maximum=GRID[kind][:2]
            left,right=g.cov(build(0.,0.)),g.cov(build(maximum,f))
        v=(1.-t)*left+t*right
        y=np.sqrt(1.-t)*(np.linalg.cholesky(left)@z0)+np.sqrt(t)*(np.linalg.cholesky(right)@z1)
    # Dense precision and normal equations, avoiding the endpoint cache,
    # whitening QR and its residual maps.
    lib=Library(g,rec['grid'])
    m,r=direct(g,lib,v,y)
    h=np.array(rec['critical'][pos])@r
    root=multiplier(g.d,m,h,LEVEL)
    same(root,scale,5.e-8)
    risk=float(tail(g.d,m,h*scale).mean())
    assert risk<=((COUNT+1)*LEVEL-1.)/COUNT+1.e-10
    return dict(max_multiplier_error=float(abs(root-scale)),risk=risk)


def reapply(g,row,banks):
    v=g.cov(row['truth'])
    y=draws(g,v,row['seed'])
    f=Fit(g,v)
    e,se=f.evaluate(y)
    oracle=e,e-g.student*se,e+g.student*se,se
    refits=0
    for bank,rec in enumerate(banks):
        for p,key in enumerate(METHODS):
            if not rec['optimizer'][p]['success']:
                continue
            candidate=Folded(g,rec,key)
            fit=candidate.apply(y,batch=768)
            m=metrics((fit.estimate,fit.lower,fit.upper,fit.diagnostic_se),oracle,f.unit)
            saved=row['methods'][key+str(bank)]
            same([m[k] for k in ['bias','sd','mean_se','mean_width','median_width']],
                 [saved[k] for k in ['bias','sd','mean_se','mean_width','median_width']])
            assert m['coverage']['count']==saved['coverage']['count'] and m['success']==M
            for effect in ['1','2.8','4']:
                assert m['power'][effect]['rejection']['count']==saved['power'][effect]['rejection']['count']
            refits+=M
    return refits


def audit(file):
    data=json.loads(file.read_text())
    for key,code in data['sources']['files'].items():
        assert digest(ROOT/key)==code
    assert set(data['panel'])==set(NAMES)
    counts=Counter()
    hashes=set()
    sd_error=0.
    refits=0
    bindings=[]
    for i,name in enumerate(NAMES):
        g=design(i)
        info=design_info(g)
        p=data['panel'][name]
        banks=p['preparation']
        assert p['geometry']==info and len(banks)==2 and len(p['results'])==45
        for k,rec in enumerate(banks):
            assert rec['design']==info and rec['seed']==[4620100,i,k]
            assert rec['training']==rec['calibration']==COUNT==2048
            cover(g,rec)
            for pos in range(2):
                bindings.append(verify_binding(g,rec,pos))
        cases=scenarios(i)
        assert len(cases)==45
        for j,(law,row) in enumerate(zip(cases,p['results'])):
            assert row['index']==j and row['seed']==[4620101,i,j]
            assert packed(row['truth'])==packed(law) and row['input_sha256'] not in hashes
            hashes.add(row['input_sha256'])
            sd_error=max(sd_error,reproduce(g,g.cov(law),row))
            known=row['methods']['known']
            counts.update(cells=1,independent_datasets=M,known_failed=int(not known['coverage_pass']))
            assert set(row['methods'])=={'known','balanced0','balanced1','mean0','mean1'}
            for key,item in row['methods'].items():
                result(item,known)
                counts.update(comparisons=1,failed_fits=item['failure']['count'])
                if key!='known':
                    info=banks[int(key[-1])]['optimizer'][METHODS.index(key[:-1])]
                    assert item['prepared']==info['success']
                assert item['accepted']==(item['passes'] and item['prepared'])
            if j in (10,29):
                refits+=reapply(g,row,banks)
        for offset,(kind,center) in enumerate(CENTERS.items()):
            maximum=GRID[kind][1]
            span=GRID[kind][5]
            items=cases[29+offset*8:37+offset*8]
            freq=[item[-1][-1] for item in items]
            weights=[item[-1][0] for item in items]
            assert sorted(int(8*(f-center+span)/(2*span)) for f in freq)==list(range(8))
            assert sorted(int(8*v/maximum) for v in weights)==list(range(8))
        for j in range(7):
            expected=1.+1./PERIODS[i]+[-.009,-.004,-.002,0.,.002,.004,.009][j]
            same(cases[22+j][-1][-1],expected)
        print(name,'verified all 45 cases and both calibration banks',flush=True)
    return dict(panel='folded',input=digest(file),auditor=digest(Path(__file__)),
                helpers=digest(ROOT/'audit.py'),loader=digest(ROOT/'audit_tools.py'),
                max_unit_sd_difference=sd_error,counts=dict(counts),independent_refits=refits,
                binding_checks=bindings)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    answer=audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n')
