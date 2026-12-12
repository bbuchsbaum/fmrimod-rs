"""Replay all simulated inputs and exact GLS gates using an independent SVD on innovations."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import binomtest
from scipy.stats import norm

from panel import CELLS, COMPONENTS, DESIGNS, PRIMARY, CONTROLS, MODES, BLOCK, M
from physical import ROOT,digest
from trajectories import task
from receipts import packed,array_hash,design_info
import focus
import band_study
import coexist_study

SPECS={
    'simulations': (DESIGNS,4620001,None),
    'focus': (focus.NAMES,4620051,None),
    'bands': (band_study.NAMES,4620041,band_study.TRUTHS),
    'joint': (coexist_study.NAMES,4620061,coexist_study.TRUTHS),
}


def expected(which,name,label):
    if which=='simulations':
        keys=set(MODES[name])|{'known','fixed1'}
        if name in PRIMARY and label in [PRIMARY[name],*CONTROLS]:
            keys.update(['directional','old_hull','fixed_hull'])
        return keys
    if which=='focus':
        return {'known','fixed','fixed_focus0','fixed_focus1','cap45','cap45_focus0','cap45_focus1'}
    if which=='bands':
        return {'known','fixed','discrete','typical','wide'}
    return {'known','fixed','lattice','continuous'}


def same(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)


def wilson(row,n):
    assert row['n']==n and 0<=row['count']<=n
    ci=binomtest(row['count'],n).proportion_ci(method='wilson')
    same(row['wilson'],[ci.low,ci.high])
    same(row['rate'],row['count']/n)
    return ci.low,ci.high


def result(r,known):
    assert r['attempts']==M
    n=r['success']
    failure=wilson(r['failure'],M)
    assert r['failure']['count']==M-n
    coverage=wilson(r['coverage'],n)
    eligible=bool(failure[1]<=.01 and coverage[0]>=.93 and coverage[1]<=.97)
    assert eligible==r['coverage_pass']
    assert r['conditional_misses']==n-r['coverage']['count']
    same(r['joint'],r['coverage']['count']/M)
    a=r['relative_width']
    same(a['value'],np.mean(a['interval']))
    assert a['interval'][0]<=a['value']<=a['interval'][1]
    assert known['success']==M and r['paired']==n
    if n==M:
        same(a['value'],r['mean_width']/known['mean_width'])
    if r['mean_se'] is not None:
        same(r['se_ratio'],r['mean_se']/r['sd'])
    for key,item in r['power'].items():
        wilson(item['rejection'],n)
        delta=item['loss']
        same(delta['value'],np.mean(delta['interval']))
        assert delta['interval'][0]<=delta['value']<=delta['interval'][1]
        if n==M:
            # Recover integer counts for both discordance directions independently.
            ref=known['power'][key]['rejection']['count']
            actual=item['rejection']['count']
            same(delta['value'],(ref-actual)/M)
            half=(delta['interval'][1]-delta['interval'][0])/2
            var=(half/norm.ppf(.975))**2*n
            discordant=var*(n-1)+n*delta['value']**2
            same(discordant,round(discordant),1.e-8)
            both=(ref+actual-round(discordant))/2
            assert both.is_integer() and max(0,ref+actual-M)<=both<=min(ref,actual)
    ok=bool(a['interval'][1]<=1.25 and r['power']['2.8']['loss']['interval'][1]<=.10)
    assert r['precision_pass']==ok
    assert r['passes']==bool(eligible and known['coverage_pass'] and ok)
    assert r['se_pass']==bool(eligible and known['coverage_pass'] and
                             r['se_ratio'] is not None and .95<=r['se_ratio']<=1.05)


def reproduce(g,v,item):
    # The simulation estimator fits GLS to correlated outcomes. Here SVD
    # acts directly on uncorrelated draws, using Pythagoras for residuals.
    chol=np.linalg.cholesky(v)
    x=solve_triangular(chol,g.x,lower=True)
    u,s,vt=np.linalg.svd(x,full_matrices=False)
    direction=(g.c@vt.T)/s
    unit=float(np.linalg.norm(direction))
    same(unit,item['unit'])
    assert array_hash(v)==item['covariance_sha256']
    rng=np.random.default_rng(item['seed'])
    y=np.empty((g.n,M))
    e,se=np.empty(M),np.empty(M)
    for start in range(0,M,BLOCK):
        seg=slice(start,start+BLOCK)
        z=rng.normal(size=y[:,seg].shape)
        y[:,seg]=chol@z
        fitted=u.T@z
        e[seg]=direction@fitted
        se[seg]=unit*np.sqrt(((z*z).sum(axis=0)-(fitted*fitted).sum(axis=0))/g.d)
    if array_hash(y)!=item['input_sha256']:
        raise ValueError('simulation inputs differ, check BLAS and RNG versions')
    ref=item['methods']['known']
    same([e.mean(),e.std(ddof=1),se.mean(),2*g.student*se.mean()],
         [ref[k] for k in ['bias','sd','mean_se','mean_width']])
    assert np.count_nonzero(abs(e)<=g.student*se)==ref['coverage']['count']
    for key,val in ref['power'].items():
        shift=item['absolute_effect'] if key=='absolute' else float(key)*unit
        assert np.count_nonzero(abs(e+shift)>g.student*se)==val['rejection']['count']
    return float(abs(unit-item['unit']))


def audit(file):
    which=file.stem
    data=json.loads(file.read_text())
    for k,value in data['sources']['files'].items():
        if digest(ROOT/k)!=value:
            raise ValueError('mismatched source '+k)
    names,seed,truths=SPECS[which]
    assert set(data['panel'])==set(names)
    hashes=set()
    counts=Counter()
    errors=[]
    for i,name in enumerate(names):
        g=task(name)
        study=data['panel'][name]
        design=design_info(g)
        for k,v in design.items():
            if k=='condition':
                same(study['geometry'][k],v)
            else:
                assert study['geometry'][k]==v
        items=study['results']
        if truths is None:
            assert set(items)==set(CELLS[name])
            labels=CELLS[name]
        else:
            assert len(items)==len(truths)
            labels=range(len(truths))
        for j,label in enumerate(labels):
            r=items[label]
            law=COMPONENTS[label] if truths is None else truths[j]
            assert packed(law)==packed(r['truth'])
            assert r['seed']==[seed,i,j] and r['input_sha256'] not in hashes
            hashes.add(r['input_sha256'])
            methods=r['methods']
            assert set(methods)==expected(which,name,label)
            known=methods['known']
            counts.update(cells=1,independent_datasets=M,known_failed=int(not known['coverage_pass']))
            for key,fit in methods.items():
                result(fit,known)
                counts.update(comparisons=1,failed_fits=fit['failure']['count'])
                if key=='directional':
                    assert r['directional']['binary_sha256']==data['sources']['binary']
                    assert r['directional']['residual_df']==g.d
            if which=='simulations':
                assert r['both_banks']==(methods['fixed']['passes'] and methods['fixed1']['passes'])
            errors.append(reproduce(g,g.cov(law),r))
        print(which,name,'replayed',len(items),'cases',flush=True)
    return dict(panel=which,input=digest(file),auditor=digest(Path(__file__)),
                max_unit_sd_difference=max(errors),counts=dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('do not disable assertions')
    output=audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
