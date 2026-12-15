"""Qualification contract for the opt-in compiled directional GLS path."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy.special import stdtrit

from broader import ALPHA, train
from diagnose import digest, setup, correlation, weights
from pivots import search
from runner import ROOT, REPO, DEFAULT, run, sha
from spatial_screen import likelihood

# Frozen before cross-language comparisons. Well-conditioned full rank cases,
# original-time stationary correlation and deliberately distinct winners.
# A tolerance of 1e-8 for dense solves allows round-off in projections and
# the most persistent models. Optimizer error 1e-8 divided by the .005 ridge
# gives a local scale of 2e-6 in Student units. Allow 2e-5 on independently
# optimized quantiles and radii. Require exact covariance selections.
RAW=(2.e-9,1.e-8)
OPT=(2.e-5,2.e-5)
CDF=(2.e-8,2.e-8)
CANDIDATE='4d61f119811b63f3d570cb3deb3b4bd564bd59bf'
GRID=[(0.,0.),(.4,0.),(.75,-.27),(.86,.36),(.95,0.),(.99,-.73)]
FILES=['src/output/ordinary.rs','src/output.rs','src/reml.rs','examples/ordinary.rs','tests/ordinary.rs']


def close(a,b,tolerance):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a,b,atol=tolerance[0],rtol=tolerance[1])
    return float(abs(a-b).max())


def reference(x,c,z,y,grid,spec):
    r=shutil.which('Rscript')
    n,p=x.shape
    rows=np.asarray(spec['rows'])
    runid=np.searchsorted(np.cumsum(spec['lengths']),rows,side='right')
    data=b''.join(np.asarray(a,dtype='<f8').tobytes() for a in [x,c,z,y,grid,rows,runid])
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        (out/'input.bin').write_bytes(data)
        env=dict(os.environ,R_LIBS_USER=tmp,R_LIBS_SITE=tmp,R_DEFAULT_PACKAGES='stats,utils')
        log=subprocess.check_output([r,'--vanilla',str(ROOT/'independent.R'),tmp,
                    *map(str,[n,p,len(grid),z.shape[1],y.shape[1]])],env=env,text=True).splitlines()
        r_answer=np.fromfile(out/'answer.bin',dtype='<f8').reshape(-1,8)
        table=np.fromfile(out/'table.bin',dtype='<f8').reshape(-1,4)
    files=[Path(r),Path(log[2]),Path(log[3])/'stats/libs/stats.so',
           Path(log[3])/'stats/R/stats.rdb',Path(log[3]).parent/'lib/libR.dylib']
    info=dict(R=log[0],blas=log[1],lapack=log[2],provider={p.name:digest(p) for p in files},
              input_sha256=sha(data),table_sha256=sha(table.tobytes()),targets_sha256=sha(r_answer.tobytes()))
    return r_answer,table,info


def dense_answer(x,c,spec,grid,y):
    lk,e,se=likelihood(x,spec,y[:,:,None],grid,c)
    k=lk[:,:,0].argmax(axis=0)
    at=(k,np.arange(len(k)))
    return np.column_stack([e[at],se[at],np.array(grid)[k]])


def small(panel):
    rng=np.random.default_rng([3512009,panel])
    n=45
    rows=np.setdiff1d(np.arange(n),[1,6,7,12,20,21,22,23,27,37])
    spec=dict(lengths=[20,3,22],rows=rows.tolist())
    x=np.column_stack((rows<20,rows>=23,np.sin(.3*rows),np.cos(.4*rows)))
    c=np.array([0.,0.,.7,-.2])
    if panel==1:
        spec['lengths']=[45]
        x=np.column_stack((np.ones(len(rows)),rng.normal(size=(len(rows),3))))
        c=np.array([.1,.2,-1.,.2])
    n=len(x)
    z=rng.normal(size=(n,512))
    y=np.column_stack([np.linalg.cholesky(correlation(*p,spec['lengths'],rows))@rng.normal(size=(n,16))
                       for p in GRID])+x@rng.normal(size=(4,len(GRID)*16))
    truth,rtable,provider=reference(x,c,z,y,GRID,spec)
    py=dense_answer(x,c,spec,GRID,y)
    records=[]
    for backend,workers,cache,block in [('portable',1,0,7),('accelerate',4,2<<20,32)]:
        answers,meta=run(x,c,spec,z,y,grid=GRID,backend=backend,cache=cache,workers=workers,block=block)
        rust=np.array([[row[2],*row[3]] for row in meta['calibration']])
        np.testing.assert_array_equal(answers[:,6:],truth[:,6:])
        np.testing.assert_array_equal(answers[:,6:],py[:,2:])
        err=dict(dense=close(answers[:,:2],py[:,:2],RAW),
              R_effect_and_se=close(answers[:,:3],truth[:,:3],RAW),
              R_radii=close(answers[:,3:6],truth[:,3:6],OPT),
              R_factors=close(rust[:,0],rtable[:,0],RAW),R_critical=close(rust[:,1:],rtable[:,1:],OPT))
        print(panel,backend,err,flush=True)
        records.append(dict(backend=backend,errors=err,receipt=meta))
    return dict(panel=panel,provider=provider,records=records)


def full():
    x,_,spec=setup(0)
    grid=search()
    c=np.array([0.,0.,1.])
    rng=np.random.default_rng(3512010)
    z=rng.normal(size=(len(x),512))
    y=np.column_stack([np.linalg.cholesky(correlation(*p,spec['lengths'],spec['rows']))@
                         rng.normal(size=(len(x),3)) for p in grid])
    expected=dense_answer(x,c,spec,grid,y)
    ans,meta=run(x,c,spec,z,y,workers=4)
    other,aux=run(x,c,spec,z,y,workers=1,block=27,backend='portable')
    raw=close(ans[:,:2],expected[:,:2],RAW)
    np.testing.assert_array_equal(ans[:,6:],expected[:,2:])
    backends=close(ans,other,OPT)
    table=meta['calibration']
    assert [tuple(row[:2]) for row in table]==grid
    # Independent dense integration, original elapsed time, arbitrary oracle.
    tab=train(x,c,spec,grid,grid,z)
    factors=np.array([row[2] for row in table])
    se_error=close(factors,tab.scale(),RAW)
    q=np.array([row[3] for row in table]).T
    assert np.all(np.diff(q,axis=0)>=0)
    risk=tab.assess(factors,q,0)
    size_error=close(np.array(risk['size']),np.array([row[4] for row in table]),CDF)
    ratio_error=close(np.array(risk['ratio']),np.array([row[5] for row in table]),RAW)
    # Direct finite differences of scalar loss, independent of Rust Jacobian.
    def loss(change):
        rejection=tab.risk(critical*(1+change)[tab.k])[0]
        return (((rejection-alpha)/(5*alpha))**2).sum()+.005*(change**2).sum()
    alpha=.05
    critical=stdtrit(tab.df,.975)
    change=q[0]/critical-1
    kkt=[]
    for j in rng.choice(len(change),12,replace=False):
        h=np.zeros(len(change))
        h[j]=1.e-5
        negative=(loss(change-h)-loss(change+h))/(4*h[j])
        kkt.append(float(abs(np.clip(change[j]+negative,-.35,1.)-change[j])))
    assert max(kkt)<1.e-4
    # Mutation checks. Ignoring the run split, closing gaps and changing
    # the scale divisor must each disagree with the matched reference.
    closed=[sum(np.asarray(spec['rows'])<90),sum(np.asarray(spec['rows'])>=90)]
    wrong=[dict(lengths=[180],rows=spec['rows']),dict(lengths=closed,rows=list(range(len(x))))]
    mutations=[float(np.max(abs(dense_answer(x,c,s,grid,y[:,:48])[:,:2]-ans[:48,:2]))) for s in wrong]
    mutations.append(float(np.max(ans[:,1])*(1-np.sqrt(tab.df/len(x)))))
    assert min(mutations)>1.e-5
    return dict(targets=y.shape[1],max_absolute_error=dict(raw=raw,backend=backends,se=se_error,
                rejection=size_error,ratio=ratio_error),projected_differences=kkt,
                mutations=mutations,receipt=meta,portable=aux)


def direction_witness():
    # Small synthetic model outside the grid. Fix the normalized residual
    # and redraw its radius and the true GLS coordinates independently.
    rng=np.random.default_rng(3512011)
    t=np.arange(18)
    x=np.column_stack([np.ones(18),np.sin(.25*t)])
    c=np.array([0.,1.])
    d=16
    cov=.7*.97**abs(t[:,None]-t)+.3*.2**abs(t[:,None]-t)
    l=np.linalg.cholesky(cov)
    q=np.linalg.qr(np.linalg.solve(l,x),mode='complete')[0]
    grid=[(0.,0.),(.6,0.),(.95,0.)]
    spec=dict(lengths=[len(t)],rows=t.tolist())
    g,s,m,_=weights(x,c,cov)
    out=[]
    for j in range(4):
        v=q[:,2:]@rng.normal(size=d)
        v/=np.linalg.norm(v)
        y=l@v
        est,se,a,b=dense_answer(x,c,spec,grid,y[:,None])[0]
        base=s*np.linalg.norm(m@y)/np.sqrt(d)
        shift,ratio=(est-g@y)/base,se/base
        from scipy.special import stdtr
        p=float(stdtr(d,shift-2*ratio)+stdtr(d,-shift-2*ratio))
        n=100000
        noise=l@(v[:,None]*np.sqrt(rng.chisquare(d,n))+q[:,:2]@rng.normal(size=(2,n)))
        fitted=dense_answer(x,c,spec,grid,noise)
        assert np.all(fitted[:,2:]==[a,b])
        freq=float(np.mean(abs(fitted[:,0])>2*fitted[:,1]))
        score=(freq-p)/np.sqrt(p*(1-p)/n)
        assert abs(score)<5.
        out.append(dict(draws=n,predicted=p,direct=freq,standardized=score))
    return out


if __name__=='__main__':
    files=[REPO/'crates/fmri-reg'/p for p in FILES]+[REPO/'crates/fmri-noise/src/stationary_arma.rs',
         REPO/'Cargo.lock',*(ROOT/f for f in ['independent.R','verify.py','broader.py','pivots.py',
         'spatial_screen.py','runner.py','diagnose.py','small_sample.py'])]
    report=dict(candidate=CANDIDATE,numpy=np.__version__,scipy=scipy.__version__,
                binary=digest(DEFAULT),hashes={str(p.relative_to(REPO)):digest(p) for p in files},
                tolerance=dict(raw=RAW,optimizer=OPT,cdf=CDF),r=[small(i) for i in (0,1)],
                full=full(),directions=direction_witness())
    Path(sys.argv[1]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print(report['full']['max_absolute_error'],flush=True)
