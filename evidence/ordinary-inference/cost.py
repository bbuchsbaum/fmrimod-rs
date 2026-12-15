"""Fresh macOS staged-workload comparison of selected and calibrated outputs."""
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

import numpy as np

from diagnose import digest
from runner import payload,sha,ROOT
from verify import dense_answer
from pivots import search
from benchmark import fixture,encode

PREV=ROOT.parent/'afni-reml'
ORIGINAL=PREV/'receipts/primary-8.json'


def stage(folder,afni):
    folder.mkdir(exist_ok=True,parents=True)
    original=json.loads(ORIGINAL.read_text())
    lengths,rows=fixture(folder,50000,300,'clustered')
    source=original['source_hashes']
    actual={k:digest(folder/k) for k in ('input.nii','mask.nii','selected.f32le','censor.1D')}
    assert all(actual[k]==source[k] for k in actual)
    binary=afni.resolve()/'3dDeconvolve'
    assert digest(binary)=='15b893363e53cf51f7b862f2edef6f43b2d9de3560a1a166e95cfdce1043f52f'
    env=dict(os.environ,AFNI_DONT_LOGFILE='YES',AFNI_COMPRESSOR='NONE',OMP_NUM_THREADS='8')
    command=[str(binary),*original['design_args']]
    subprocess.run(command,cwd=folder,env=env,check=True,capture_output=True)
    matrix=folder/'design.xmat.1D'
    labels=next(s.split('"')[1].split(';') for s in matrix.read_text().splitlines() if 'ColumnLabels' in s)
    labels=[s.strip() for s in labels]
    indices=[labels.index(v) for v in ('A#0','B#0')]
    x=np.loadtxt(matrix)
    assert x.shape==(288,32)
    c=np.eye(32)[indices]
    case=dict(x=x,y_f32le='selected.f32le',features=50000,mode='adaptive',grid=3,rows=rows,
              run_lengths=lengths,contrasts=[c[:1]-c[1:],c],baseline=[i for i in range(32) if i not in indices],
              block_features=1024,workers=8,cache_bytes=32<<20)
    (folder/'case.json').write_text(json.dumps(case,default=encode)+'\n')
    actual['case.json']=digest(folder/'case.json')
    actual['design.xmat.1D']=digest(matrix)
    actual['numeric_design']=sha(x.astype('<f8').tobytes())
    actual['3dDeconvolve']=digest(binary)
    print('source equality', {k:actual[k]==v for k,v in source.items()},flush=True)
    assert actual['case.json']==source['case.json']
    (folder/'hashes.json').write_text(json.dumps(actual,indent=2)+'\n')


def compare(folder,binary,out):
    case=json.loads((folder/'case.json').read_text())
    src=json.loads((folder/'hashes.json').read_text())
    assert digest(folder/'selected.f32le')==src['selected.f32le']
    assert digest(folder/'case.json')==src['case.json']
    x=np.array(case['x'])
    c=np.array(case['contrasts'][0][0])
    spec=dict(rows=case['rows'],lengths=case['run_lengths'])
    z=np.random.default_rng(3602124).normal(size=(len(x),2048))
    y=np.fromfile(folder/'selected.f32le',dtype='<f4').reshape(len(x),-1)
    assert y.shape==(288,50000)
    chosen=np.arange(0,50000,250)
    reference=dense_answer(x,c,spec,search(),y[:,chosen].astype(float))
    receipt=dict(workload=[300,288,32,50000],workers=8,block=1024,draws=2048,seed=3602124,
                 grid=len(search()),cache_bytes=32<<20,mode='A minus B',
                 source=src,platform=platform.platform(),hashes=dict(script=digest(Path(__file__)),
                 runner=digest(ROOT/'runner.py'),binary=digest(binary),generator=digest(PREV/'benchmark.py'),
                 primary=digest(ORIGINAL)),trials=[])
    assert platform.system()=='Darwin'
    def trial(label,num):
        args,data=payload(x,c,spec,z if label=='calibrated' else z[:,:0],y[:,:num],
                          block=1024,workers=8,cache=32<<20)
        load=os.getloadavg()
        start=time.perf_counter()
        p=subprocess.run(['/usr/bin/time','-l',str(binary),args],input=data,capture_output=True)
        wall=time.perf_counter()-start
        if p.returncode!=0:
            raise RuntimeError(p.stderr[-500:])
        log=p.stderr.decode()
        meta=json.loads(log.splitlines()[0])
        rss=int(re.search(r'(\d+)\s+maximum resident set size',log)[1])
        timing=re.search(r'([0-9.]+) real\s+([0-9.]+) user\s+([0-9.]+) sys',log)
        values=np.frombuffer(p.stdout,dtype='<f8').reshape(num,8)
        assert np.isfinite(values).all()
        if label=='calibrated':
            assert np.all(values[:,2:6]>0.) and np.all(np.diff(values[:,3:6],axis=1)>=0.)
        table=meta.pop('calibration')
        meta.update(wall=wall,rss_bytes=rss,load=load,process_seconds=[float(v) for v in timing.groups()],
            table_sha256=sha(json.dumps(table).encode()),input_sha256=sha(data),output_sha256=sha(p.stdout),
            label=label,columns=num)
        print(label,num,'seconds',round(meta['setup'],3),round(meta['fitting'],3),round(wall,3),
              'MiB',round(rss/2**20,2),flush=True)
        return meta,values
    receipt['pilot']=[trial(label,1024)[0] for label in ['conditional','calibrated']]
    orders=[['conditional','calibrated'],['calibrated','conditional'],['conditional','calibrated']]
    for order in orders:
        paired=[trial(label,50000) for label in order]
        left,right=[a[:,[0,1,6,7]] for _,a in paired]
        np.testing.assert_array_equal(left,right)
        np.testing.assert_array_equal(left[chosen,2:],reference[:,2:])
        np.testing.assert_allclose(left[chosen,:2],reference[:,:2],atol=2e-8,rtol=2e-8)
        receipt['trials'].append(dict(runs=[meta for meta,_ in paired],
            matched_hash=sha(left.tobytes()),matched_columns=len(left),dense_subset=len(chosen),
            dense_max_error=float(abs(left[chosen]-reference).max())))
        out.write_text(json.dumps(receipt,indent=2)+'\n')
    receipt['medians']={}
    for label in orders[0]:
        subset=[r for pair in receipt['trials'] for r in pair['runs'] if r['label']==label]
        assert len(set(r['output_sha256'] for r in subset))==1
        receipt['medians'][label]={k:statistics.median(r[k] for r in subset)
            for k in ['setup','fitting','total','wall','rss_bytes']}
    out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='stage': stage(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='measure': compare(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
    else: raise ValueError('expected stage or measure')
