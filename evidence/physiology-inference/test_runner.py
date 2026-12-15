"""Application parity and failure cases, including the executable research interface."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np

from checks import fixture,close
from physical import ROOT,digest
from research import (calibrate,freeze,Reused,read_design,prepare_file,apply_file,versions,
                      packed,FAMILIES)


def inputs(g):
    return dict(x=g.x,c=g.c,rows=np.array(g.spec['rows']),lengths=np.array(g.spec['lengths']),
                tr=np.asarray(g.tr))


def fail(fn):
    try:
        fn()
    except (ValueError,FileExistsError):
        return 1
    raise AssertionError('accepted invalid input')


def check(folder):
    g=fixture()
    x=inputs(g)
    rng=np.random.default_rng(4610044)
    y=rng.normal(size=(g.n,113))
    y[:,-1]=np.nan
    y[:,-2]=g.x[:,0]
    alt=y.copy()
    alt+=g.x@np.tile(np.array([0.,0.,.6,-.2])[:,None],(1,y.shape[1]))
    shift=float(np.array([0.,0.,.6,-.2])@g.c)
    valid=tuple(range(111))
    wrong=0
    steps={}
    for j,family in enumerate(FAMILIES):
        seed=4610045+j
        b,h=(.286,1.016) if family in ('fixed','bands') else (None,None)
        fit=calibrate(g,family,seed,b,h)
        rec=freeze(fit,family,b,h)
        path=folder/(family+'.json')
        path.write_bytes(packed(rec)+b'\n')
        restored=Reused(g,json.loads(path.read_text()))
        first=fit.apply(y)
        second=restored.apply(alt,batch=17)
        np.testing.assert_array_equal(first.delivered,second.delivered)
        np.testing.assert_array_equal(np.flatnonzero(first.delivered),valid)
        err=0.
        for field in ['lower','upper','estimate','diagnostic_se']:
            a=getattr(first,field)
            z=getattr(second,field)
            assert np.isnan(z[-2:]).all()
            err=max(err,close((z-a)[:-2],0. if field=='diagnostic_se' else shift,1.e-9))
        steps[family]=dict(max_error=err,delivered=int(first.delivered.sum()),
                           fitted=len(fit.model.library.fits),scale=float(fit.model.scale))
        print(family,steps[family],flush=True)
        wrong+=fail(lambda:Reused(g,dict(rec,sha256='0'*64)))
        if family=='fixed':
            fixed=rec
            file=folder/'design.npz'
            np.savez(file,**x)
            target=folder/'data.npz'
            np.savez(target,y=y,**x)
            bank=folder/'prepared.json'
            ans=folder/'answer.npz'
            cli=[sys.executable,str(ROOT/'research.py')]
            subprocess.run([*cli,'prepare',file,bank,'--family','fixed','--breath',str(b),
                            '--heart',str(h),'--seed',str(seed)],cwd=folder,check=True)
            subprocess.run([*cli,'apply',bank,target,ans,'--batch','19'],cwd=folder,check=True)
            with np.load(ans,allow_pickle=False) as data:
                assert str(data['bank_hash'])==json.loads(bank.read_text())['sha256']
                np.testing.assert_array_equal(data['delivered'],first.delivered)
                for field in ['estimate','diagnostic_se','lower','upper']:
                    close(data[field][:-2],getattr(first,field)[:-2],1.e-9)
            wrong+=fail(lambda:prepare_file(target,bank,'fixed',seed,b,h))
            wrong+=fail(lambda:apply_file(bank,target,ans,12))
    # An unrelated simulation count is part of the legacy fixture metadata.
    legacy=read_design(x)
    legacy.spec['count']=5000
    again=Reused(legacy,fixed).apply(y)
    assert np.array_equal(again.delivered,first.delivered)
    for key,value in [('x',g.x*1.01),('c',-g.c),('rows',np.r_[0,2,x['rows'][2:]]),
                      ('lengths',np.array([20,24])),('tr',np.array(1.31))]:
        replacement=read_design(dict(x,**{key:value}))
        wrong+=fail(lambda:Reused(replacement,fixed))
    wrong+=fail(lambda:calibrate(g,'fixed',0))
    wrong+=fail(lambda:calibrate(g,'population',0,.3,1.))
    wrong+=fail(lambda:read_design(dict(x,x=g.x.astype(complex))))
    return dict(versions=versions(),script=digest(Path(__file__)),families=steps,
                rejected=wrong,observations=g.n,targets=y.shape[1])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        result=check(Path(folder))
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
