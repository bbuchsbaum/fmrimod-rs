"""Compiled assignment API versus direct R ranks and public pseudo-events."""
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from assignment import invert
from external import load, nuisance, pseudo, scale, valid_design
from runner import sha, REPO,ROOT
from diagnose import digest

BINARY=REPO/'target/release/examples/randomized_labels'
REVISION='ed055f87509de56f37a1914ffe26908b0c18a5df'


def encode(z,x,y):
    data=b''.join(a.astype('<f8',copy=False).tobytes() for a in [z,x,y])
    size=[str(i) for i in [len(x),z.shape[1],x.shape[1],y.shape[1]]]
    return data,size


def compare(z,x,y,ranks=None):
    data,size=encode(z,x,y)
    expected=invert(z,x,y)
    raw=np.array(expected[:3]).T
    q=np.linalg.qr(z)[0]
    w=x-q@(q.T@x)
    w/=np.linalg.norm(w,axis=0)
    scores=abs(w.T@y)
    p=(scores>=scores[0]-1.e-10).mean(axis=0)
    checks=[]
    for backend in ('portable','accelerate'):
        env=os.environ.copy()
        if backend=='portable': env['ORDINARY_PORTABLE']='1'
        else: env.pop('ORDINARY_PORTABLE',None)
        blob=subprocess.check_output([str(BINARY),*size],input=data,env=env)
        res=json.loads(blob)
        assert res['ties']==expected[-1] and res['backend'].lower()==backend
        ans=np.array([[h,*limits,pval] for h,limits,pval in res['fits']])
        # Allow the compiled outward guard (proportional to n*epsilon) and
        # QR versus SVD projection. Compare rank counts without tolerance.
        np.testing.assert_allclose(ans[:,:3],raw,rtol=2.e-8,atol=2.e-8)
        np.testing.assert_array_equal(ans[:,3],p)
        if ranks is not None:
            beta=(np.arange(-4,9)/4.)[:,None]
            decisions=(ans[:,1]<=beta)&(beta<=ans[:,2])
            np.testing.assert_array_equal(decisions,ranks>.05)
            np.testing.assert_array_equal(ans[:,3],ranks[4])
        checks.append(dict(backend=backend,output_sha256=sha(blob),
                           max_error=float(abs(ans[:,:3]-raw).max())))
    return dict(input_sha256=sha(data),checks=checks,attempts=y.shape[1],
                ties=expected[-1],schedules=x.shape[1],rejections=int(np.sum(p<=.05)))


def synthetic():
    rng=np.random.default_rng(3512013)
    t=np.arange(32)
    z=np.column_stack([np.ones(len(t)),t,t**2])
    labels=np.array(list(product((-1.,1.),repeat=7))).T
    base=rng.normal(size=(len(t),7)).cumsum(axis=0)
    x=base@labels
    y=rng.standard_t(4,(len(t),40)).cumsum(axis=0)+x[:,[0]]*rng.uniform(-2,2,40)
    data,size=encode(z,x,y)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'input.bin').write_bytes(data)
        env=dict(os.environ,R_LIBS_SITE=tmp,R_LIBS_USER=tmp,R_DEFAULT_PACKAGES='stats,utils')
        log=subprocess.check_output(['Rscript','--vanilla',str(ROOT/'randomized.R'),tmp,*size],
                                    text=True,env=env).splitlines()
        ranks=np.fromfile(root/'ranks.bin',dtype='<f8').reshape(13,-1)
        result=compare(z,x,y,ranks)
    result.update(R=log[0],provider=digest(Path(log[3])/'stats/R/stats.rdb'),
                  decisions=int(ranks.size),ranks_sha256=sha(ranks.tobytes()))
    return result


def public(root):
    sources=json.loads((ROOT/'results/sources.json').read_text())
    results=[]
    for i,s in enumerate(sources['rest']):
        d=load(root,s,sources['records'][s])
        if d is None:
            results.append(dict(excluded=i))
            continue
        fd=d['fd0']
        n=len(fd)
        keep=(np.arange(n)>=4)&np.isfinite(fd)&(fd<=.5)
        drift=np.column_stack([np.cos(np.pi*k*(np.arange(n)+.5)/n) for k in range(1,1+int(n*2/128))])
        trial,common=pseudo(n,2.,i,'randomized')
        z=nuisance(np.column_stack([drift,d['motion0'],d['compcor'],common])[keep])
        if z is None or valid_design(np.column_stack([z,trial[keep,0]])):
            results.append(dict(excluded=i))
            continue
        y=scale(d['y0'][:,:,keep])[:,:,0]
        y=y[:,np.isfinite(y).all(axis=0)]
        results.append(compare(z,trial[keep],y))
    return results


if __name__=='__main__':
    files=[ROOT/f for f in ['check_randomization.py','assignment.py','randomized.R','external.py','results/sources.json']]
    files+=[REPO/'crates/fmri-reg'/f for f in ['src/output/randomization.rs','src/output.rs','src/lib.rs',
             'tests/randomization.rs','examples/randomized_labels.rs']]
    report=dict(candidate=REVISION,hashes={str(p.relative_to(REPO)):digest(p) for p in files},
                binary=digest(BINARY),synthetic=synthetic(),rest=public(Path(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('synthetic',report['synthetic']['checks'],'public',sum(s.get('attempts',0) for s in report['rest']))
