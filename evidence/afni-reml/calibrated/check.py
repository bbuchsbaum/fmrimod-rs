"""Independent dense verification of matched ranks, REML reselection and bootstrap tails."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm
import study
from reference import correlation

# Full stationary covariance, Cholesky whitening and QR on the original
# three design columns. This does not use either Rust whitening recurrence
# or the reference.py REML objective implementation.
def fit(x,y,spec,a,b):
    l = np.linalg.cholesky(correlation(a,b,spec['lengths'],spec['rows']))
    xw = solve_triangular(l,x,lower=True)
    yw = solve_triangular(l,y,lower=True)
    q,r = np.linalg.qr(xw)
    projection = q.T @ yw
    rss = np.sum((yw-q@projection)**2,axis=0)
    df = len(x)-x.shape[1]
    score = df*np.log(rss)+2*(np.log(np.diag(l)).sum()+np.log(abs(np.diag(r))).sum())
    return np.array([score, projection[-1]/r[-1,-1], np.sqrt(rss/df)/abs(r[-1,-1])])


def search(x,y,spec,stock):
    if stock:
        pairs = [(i,j) for i in range(9) for j in range(-8,9) if i+j>0 or (i,j)==(0,0)]
        params = np.array(pairs)/10
    else:
        params = np.array([(a,b) for a in [0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.975,.99]
                           for b in [-.8,-.6,-.4,-.2,0,.2,.4,.6,.8] if a+b>0 or a==b==0])
    values = np.stack([fit(x,y,spec,*pair) for pair in params])
    scores = values[:,0]
    if stock:
        grid = np.array(pairs)
        coarse = (grid%2==0).all(axis=1)
        centers = grid[np.where(coarse[:,None],scores,np.inf).argmin(axis=0)]
        near = (abs(grid[:,None]-centers)<=2).all(axis=2)
        scores = np.where(near|coarse[:,None],scores,np.inf)
    k = scores.argmin(axis=0)
    return params[k],values[k,1,np.arange(len(k))],values[k,2,np.arange(len(k))]


def compare(observed,e,se,nulls):
    critical = np.quantile(abs(nulls),.95,method='inverted_cdf')
    # m = 39 or 1999 makes ceil(.95 m) equal to .95 (m+1).
    p = (1+np.sum(abs(nulls)>=abs(e/se)))/(1+len(nulls))
    expected = np.array([e,se,critical,e-critical*se,e+critical*se,p])
    np.testing.assert_allclose(observed,expected,atol=1e-9,rtol=0)
    return float(np.max(abs(observed-expected)))


def dense(panel,source):
    x,_,spec,_,y,bank,batches = study.draws(panel)
    block = next(batches())[0,:,64:]
    assert np.array_equal(block[:,0],y[:,0])
    raw = json.loads((source/f'{panel}.raw').read_text())
    result = {}
    if panel!=7:
        stats,a = raw['shared'][0]
        _,e,s = fit(x,block,spec,a,0.)
        result['shared_given_ar'] = compare(stats,e[0],s[0],e[1:]/s[1:])
    _,e,s = search(x,block,spec,True)
    result['voxel'] = compare(raw['voxel'][0],e[0],s[0],e[1:]/s[1:])
    pair,e,s = search(x,block[:,:1],spec,False)
    stats,a,b = raw['bootstrap'][0]
    np.testing.assert_allclose(pair[0],[a,b],atol=1e-13,rtol=0)
    null = np.linalg.cholesky(correlation(a,b,spec['lengths'],spec['rows']))@bank
    fitted,be,bs = search(x,null,spec,False)
    result['bootstrap'] = compare(stats,e[0],s[0],be/bs)
    result['different_from_generating_pair'] = int((fitted!=pair).any(axis=1).sum())
    return result


def wilson(k,n):
    z = norm.ppf(.975)
    delta = z*np.sqrt(k*(1-k/n)+z*z/4)
    return (k+z*z/2+np.array([-delta,delta]))/(n+z*z)


def verify(path):
    doc = json.loads(path.read_text())
    assert study.digest(path.with_suffix('.raw'))==doc['output_sha256']
    for k,v in doc['hashes'].items():
        assert study.digest((study.ROOT.parent if k=='reference.py' else study.ROOT)/k)==v
    for key in ('known','shared','voxel','bootstrap','shared_student','voxel_student','bootstrap_student'):
        d = doc[key]
        n = d['delivered']
        assert d['attempts']==n+sum(d['failures'].values())==5000
        failure = wilson(5000-n,5000)[1]
        assert abs(d['failure_upper']-failure)<1e-12
        assert d['joint']==d['covered']/5000
        if n:
            lo,hi = wilson(d['covered'],n)
            np.testing.assert_allclose(d['wilson'],[lo,hi],rtol=0,atol=1e-12)
            assert d['passes']==(lo>=.93 and hi<=.97 and failure<=.01)
        else:
            assert not d['passes'] and d['coverage'] is None
    return doc['rust_sha256']


def regression():
    # Small deterministic, nonrandom inputs for tests/calibration.rs only.
    rows = [i for i in range(40) if i not in (2,10,21,25,26)]
    spec = dict(lengths=[20,20],rows=rows)
    t = np.array(rows)
    x = np.column_stack([t<20,t>=20,np.sin(t*.31)])
    y = (np.sin(t*.83)+np.cos(t*.41)+.3*x[:,2])[:,None]
    pair,e,s = search(x,y,spec,False)
    a,b = pair[0]
    i,j = np.indices((len(t),79))+1
    draws = np.sin(.233*i*j)+np.cos(.717*i+.113*j*j)
    data = np.linalg.cholesky(correlation(a,b,spec['lengths'],rows))@draws
    fitted,ne,ns = search(x,data,spec,False)
    scores = abs(ne/ns)
    return dict(ar=a,ma=b,effect=e[0],se=s[0],critical=np.sort(scores)[75],
                p=(1+int((scores>=abs(e[0]/s[0])).sum()))/80,
                different=int((fitted!=pair).any(axis=1).sum()))


if __name__=='__main__':
    source = Path(sys.argv[1])
    details = {i:dense(i,source) for i in range(11)}
    reports = list(source.glob('*.json'))+list(source.glob('1212*/*.json'))
    hashes = {verify(p) for p in reports}
    assert len(reports)==26 and len(hashes)==1
    print(json.dumps(dict(script=study.digest(Path(__file__)),rust=hashes.pop(),
                          panels=len(reports),regression=regression(),first_target_absolute_errors=details),indent=2))
