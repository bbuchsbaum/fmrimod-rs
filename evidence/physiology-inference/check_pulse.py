"""Validate all six numerical bounds and independently repeat the exclusion in R."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np

from pulse_power import NAMES,ALTS,N,BLOCK,TRAIN,LEVELS,SHIFT,ROOT,digest,design,shapes,signature
from receipts import packed


def check(file):
    record=json.loads(file.read_bytes())
    assert record['alternatives']==ALTS and record['draws']==N and record['block']==BLOCK
    assert record['pilot']==TRAIN and record['shift']==SHIFT
    assert set(record['designs'])==set(NAMES)
    for part in (record['sources'],record['versions']['sources']):
        for f,h in part.items():
            assert digest(ROOT/f)==h
    for i,name in enumerate(NAMES):
        data=record['designs'][name]
        assert data['design']==signature(design(i))
        assert packed(data['laws'])==packed(shapes(i))
        assert data['pilot_seed']==[4610096,i] and len(data['results'])==len(LEVELS)
        assert max(data['checks'].values())<1.e-9
        for j,level in enumerate(LEVELS):
            rule=data['results'][j]
            assert rule['seed']==[4620106,i,j] and rule['size']==level
            assert len(rule['a'])==len(ALTS) and len(rule['k'])==len(data['laws'])
            assert min(rule['a']+rule['k'])>=0 and abs(sum(rule['a'])-1.)<1.e-14
            assert 0<=rule['mean']<=1
            dual=level*sum(rule['k'])+rule['mean']
            margin=np.sqrt(np.log(6000.)/(2*N))
            assert abs(rule['dual']-dual)<1.e-14 and abs(rule['margin']-margin)<1.e-14
            assert abs(rule['upper']-min(1.,dual+margin))<1.e-14
            assert rule['excluded']==(rule['upper']<data['target'])
            assert abs(data['target']-(data['known']-.10))<1.e-14
    g=design(2)
    assert g.tr==1. and len(g.spec['lengths'])==1
    data=record['designs']['transfer28']
    rule=data['results'][0]
    laws=[]
    for i,(law,k) in enumerate(zip(data['laws'],rule['k'])):
        a=rule['a'][i] if i<len(ALTS) else 0.
        if k or a:
            weight,hz=(.30,1.016) if law=='alias' else (law[-1][0],law[-1][2])
            laws.append([weight,hz,a,k])
    version=subprocess.check_output(['Rscript','--vanilla','-e','cat(R.version.string)'],text=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        np.savetxt(folder/'design',np.column_stack([g.spec['rows'],g.x]),fmt='%.17g')
        np.savetxt(folder/'laws',laws,fmt='%.17g')
        output=folder/'answer'
        subprocess.run(['Rscript','--vanilla',ROOT/'pulse_reference.R',folder,output],check=True)
        values=np.genfromtxt(output,names=True)
        ref={k:float(values[k]) for k in values.dtype.names}
        hashes={k:digest(folder/k) for k in ('design','laws','answer')}
    assert ref['draws']==131072 and abs(ref['reference']-data['known'])<1.e-8
    assert abs(ref['dual']-rule['dual'])<.01
    assert ref['upper']<ref['reference']-.10 and rule['excluded']
    return dict(input=digest(file),sources={p:digest(ROOT/p) for p in
                ['check_pulse.py','pulse_reference.R','pulse_power.py']},
                verified_rows=6,version=version,seed=4610101,reference=ref,
                dual_difference=ref['dual']-rule['dual'],hashes=hashes)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    answer=check(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as dest:
        dest.write(json.dumps(answer,indent=2,allow_nan=False)+'\n')
    print(answer['reference'])
