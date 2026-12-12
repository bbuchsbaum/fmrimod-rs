"""Check supplied-design study output against independent GLS and actual shifted refits."""
from pathlib import Path
import json
import sys

import numpy as np

from audit_tools import reproduce,result,same
from check_design import scenarios,run
from research import ROOT,Reused,read_design,digest
from validate import draws


def check(example,folder):
    archive=json.loads(example.read_text())
    design=folder/'design.npz'
    bank=folder/'bank.json'
    cases=ROOT/'scenarios.json'
    inputs=scenarios(cases.read_text())
    assert archive['input_sha256']==digest(cases)
    for k,v in archive['sources'].items():
        assert digest(ROOT/k)==v
    with np.load(design,allow_pickle=False) as x:
        g=read_design(x)
    record=json.loads(bank.read_text())
    assert record['sha256']==archive['bank_sha256']
    model=Reused(g,record)
    assert archive['family']=='fixed' and g.d==155
    assert archive['seed']==4610083 and archive['draws_per_case']==40000
    assert list(archive['results'])==list(inputs)
    decisions=[]
    worst=0.
    for i,(name,row) in enumerate(archive['results'].items()):
        law=inputs[name]
        assert law==row['truth'] and row['seed']==[4610083,4620090,i] and row['absolute_effect']==.5
        v=g.cov(law)
        reproduce(g,v,row)
        m=row['methods']
        for fit in m.values():
            result(fit,m['known'])
        decisions.append(m['candidate']['passes'])
        y=draws(g,v,row['seed'])
        fit=model.apply(y,batch=913)
        assert fit.delivered.all()
        same((fit.upper-fit.lower).mean(),m['candidate']['mean_width'])
        # An actual refit on all observations, using a different batch size.
        added=g.x@(g.c/(g.c@g.c))*.5
        changed=model.apply(y+added[:,None],batch=631)
        assert changed.delivered.all()
        for key in ['estimate','lower','upper']:
            err=np.max(abs(getattr(changed,key)-getattr(fit,key)-.5))
            assert err<=1.e-9
            worst=max(worst,float(err))
        hits=((changed.upper<0.)|(changed.lower>0.)).sum()
        assert hits==m['candidate']['power']['absolute']['rejection']['count']
    assert decisions==[True,False,False]
    invalid=['{}','[]','{"a": [], "a": []}','{" ": [[1,0,0]]}','{"a": [[0.3,0,0]]}',
             '{"a": [[1,0,1]]}','{"a": [[1,-2,0]]}','{"b": [[true,2,1]]}','{"bad":[[1,NaN,0]]}',
             '{"a": [[1,3]]}','{"a": [[1,0,0],[-1,4,0]]}','{"a": [[1,2,"3"]]}']
    rejected=0
    for spec in invalid:
        try:
            scenarios(spec)
        except ValueError:
            rejected+=1
    assert rejected==len(invalid)
    for wrong,effect in [(folder/'data.npz',.5),(design,0.),(design,float('inf'))]:
        try:
            run(wrong,bank,cases,4610083,effect)
        except ValueError:
            rejected+=1
    assert rejected==len(invalid)+3
    return dict(script=digest(Path(__file__)),audit=digest(ROOT/'audit.py'),loader=digest(ROOT/'audit_tools.py'),
                input=digest(example),cases=len(inputs),actual_refits=40000*len(inputs),
                largest_shift_error=worst,rejected=rejected)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    summary=check(Path(sys.argv[1]),Path(sys.argv[2]))
    print(summary)
    Path(sys.argv[3]).write_text(json.dumps(summary,indent=2)+'\n')
