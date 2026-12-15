"""Run PROTOCOL.md. Use independent, disjoint training, control and target draws."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy
from scipy.stats import binomtest, t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reference import correlation, dense_fit, encode

SEED = 12122026
N = 5000
C = np.array([[0., 0., 1.]])
PAIRS = [(0., 0.), (.45, .25), (.7, -.2), (.8, .6), (.4, 0.), (.95, 0.),
         (.4, 0.), (.4, 0.), (.8, .6), (.8, .6), (.95, 0.)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(panel):
    n = 20 if panel == 6 else 90
    scans = np.arange(2*n)
    rows = scans[scans % 5 < 2] if panel == 7 else scans[scans % 11 != 0]
    truth = .5 if panel in (8, 9) else 0.
    if panel not in (6, 7):
        rows = np.setdiff1d(rows, [24, 25, 26, 91, 92])
    reg = np.sin(scans*.071)
    if truth:
        h = np.arange(25, dtype=float)
        h = h**5*np.exp(-h)
        on = (np.arange(n) % 30 < 15) if panel == 8 else np.isin(np.arange(n), [4,15,29,38,55,68,78])
        signal = np.convolve(on, h/h.max())[:n]
        reg = np.tile(signal/signal.max(), 2)
    x = np.column_stack([rows < n, rows >= n, reg[rows]])
    return x, truth, dict(rows=rows.tolist(), lengths=[n,n], count=N)


def assess(e, se, radius, truth, failures):
    size = len(e)
    assert size + sum(failures.values()) == N
    upper = binomtest(N-size, N).proportion_ci(method='wilson').high
    result = dict(attempts=N, delivered=size, failures=failures, failure_upper=upper,
                  covered=0, coverage=None, joint=0., passes=False)
    if size:
        assert np.isfinite([e,se,radius]).all() and min(se)>0 and min(radius)>0
        covered = int((abs(e-truth) <= radius).sum())
        bounds = binomtest(covered,size).proportion_ci(method='wilson')
        result.update(covered=covered, coverage=covered/size, joint=covered/N,
                      wilson=list(bounds), passes=bool(bounds.low>=.93 and bounds.high<=.97 and upper<=.01),
                      bias=float(e.mean()-truth), empirical_sd=float(e.std(ddof=1)) if size>1 else None,
                      mean_se=float(se.mean()), mean_half_width=float(radius.mean()),
                      reject_zero=float((abs(e)>radius).mean()))
    return result


def draws(panel):
    x, truth, spec = setup(panel)
    def rng(i):
        return np.random.default_rng([SEED,panel,i])
    def cov(pair):
        return correlation(*pair,spec['lengths'],spec['rows'])
    n = len(x)
    sigma = cov(PAIRS[panel])
    target = np.linalg.cholesky(sigma) @ rng(0).standard_normal((n,N)) + x[:,2,None]*truth
    bank = rng(3).standard_normal((n,1999))
    train, null = rng(1), rng(2)
    factors = [np.linalg.cholesky(cov(pair)) for pair in PAIRS[:4]]
    matched = np.linalg.cholesky(cov(PAIRS[0] if panel==10 else PAIRS[panel]))
    def batches():
        for start in range(0,N,50):
            batch = np.empty((min(N-start,50),n,104))
            for i, factor in enumerate(factors):
                part = batch[:,:,i:64:4]
                part[:] = factor @ train.standard_normal(part.shape)
            batch[:,:,64] = target[:,start:start+len(batch)].T
            batch[:,:,65:] = matched @ null.standard_normal(batch[:,:,65:].shape)
            yield batch
    return x,truth,spec,sigma,target,bank,batches


def run(panel, rust, out):
    x,truth,spec,sigma,y,bank,batches = draws(panel)
    student = t.ppf(.975,len(x)-3)
    known = dense_fit(x,y,sigma,[C],(0,1))['tests'][0]
    se = known['se'][0]
    result = dict(panel=panel, pair=PAIRS[panel], seed=SEED, truth=truth, spec=spec,
                  numpy=np.__version__, scipy=scipy.__version__, rust_sha256=digest(rust),
                  hashes={p.name:digest(p) for p in [Path(__file__), ROOT/'PROTOCOL.md', ROOT.parent/'reference.py']},
                  known=assess(known['effect'][0],se,student*se,truth,{}))
    assert panel>=6 or result['known']['passes']
    sha = hashlib.sha256()
    raw = out/f'{panel}.raw'
    with raw.open('wb') as log, subprocess.Popen([rust,json.dumps(spec)], stdin=subprocess.PIPE,stdout=log) as proc:
        def send(a):
            b = a.astype('<f8',copy=False).tobytes()
            sha.update(b)
            proc.stdin.write(b)
        for data in (x,y,bank):
            send(data)
        for batch in batches():
            for item in batch:
                send(item[:,:64])
                send(item[:,64:])
        proc.stdin.close()
        assert proc.wait()==0
    data = json.loads(raw.read_text())
    result.update(input_sha256=sha.hexdigest(),output_sha256=digest(raw),seconds=data['seconds'],
                  selected_pairs=data['pairs'])
    for name in ('shared','voxel','bootstrap'):
        entries = data[name]
        failures = dict(Counter(v for v in entries if isinstance(v,str)))
        ok = [v for v in entries if isinstance(v,list)]
        stats = [v if name=='voxel' else v[0] for v in ok]
        effect,se,k,lo,hi,p = np.asarray(stats).reshape(-1,6).T
        np.testing.assert_allclose(lo,effect-k*se,rtol=0,atol=1e-13)
        np.testing.assert_allclose(hi,effect+k*se,rtol=0,atol=1e-13)
        assert ((p>.05)==((lo<=0)&(hi>=0))).all()
        result[name] = assess(effect,se,k*se,truth,failures)
        result[name+'_student'] = assess(effect,se,student*se,truth,failures)
        if ok:
            result[name]['mean_critical'] = float(k.mean())
            if name=='bootstrap':
                result[name]['upper_ar'] = float(np.mean([v[1]==.99 for v in ok]))
    (out/f'{panel}.json').write_text(json.dumps(result,indent=2,default=encode,allow_nan=False)+'\n')
    print(panel, {k:v['coverage'] for k,v in result.items() if isinstance(v,dict) and 'coverage' in v},
          data['seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rust',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('panels',type=int,nargs='+')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for index in args.panels:
        run(index,args.rust.resolve(),args.out)
