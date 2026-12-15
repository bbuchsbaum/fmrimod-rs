"""Supplementary checks outside the five confirmatory comparisons.

Actual Nilearn fits plus a coefficient-smoothing baseline. The latter is
a volume implementation of a strategy, not BayesfMRI or CIFTI software.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import nilearn
from nilearn.glm.first_level import run_glm
from scipy.linalg import toeplitz
from scipy.ndimage import gaussian_filter

from native import ROOT,digest
from native_batch import BATCHES,CHUNK
from rust_batch import check_lock
from simulation import draw,TASKS
from public_test import load_pair
from metrics import angular_loss,interval

METHODS=("Nilearn-AR1","Nilearn-AR6","smoothed-YW6")
SEED=5128100


def acf(ar,lags):
    """Yule-Walker equations for the stationary correlation implied by each AR."""
    n,p=ar.shape
    assert lags>=p
    c=np.broadcast_to(np.eye(p),(n,p,p)).copy()
    for i in range(p):
        for j in range(p):
            if i!=j:
                c[:,i,abs(i-j)-1]-=ar[:,j]
    out=np.ones((n,1+lags))
    try:
        out[:,1:p+1]=np.linalg.solve(c,ar[:,:,None])[:,:,0]
    except np.linalg.LinAlgError:
        for i in range(n):
            try:
                out[i,1:p+1]=np.linalg.solve(c[i],ar[i])
            except np.linalg.LinAlgError:
                out[i,1:p+1]=np.nan
    for j in range(p+1,1+lags):
        out[:,j]=np.sum(ar*out[:,j-p:j][:,::-1],axis=1)
    lag=np.abs(np.subtract.outer(np.arange(p+1),np.arange(p+1)))
    ok=np.isfinite(out).all(axis=1)
    ok[ok]=np.linalg.eigvalsh(out[ok][:,lag])[:,0]>1.e-10
    out[~ok]=np.nan
    return out


def nilearn_fit(order,x,y,ids,lags):
    labels,results=run_glm(y,x,noise_model="ar"+str(order),bins=100,n_jobs=1,
                           random_state=SEED,verbose=0)
    ar=np.full((len(ids),order),np.nan)
    t=np.full((len(ids),3),np.nan)
    subset=labels[ids]
    for label in np.unique(subset):
        choice=np.flatnonzero(subset==label)
        pos=np.searchsorted(np.flatnonzero(labels==label),ids[choice])
        result=results[label]
        item=result.Tcontrast(np.eye(x.shape[1])[-1])
        ar[choice]=result.model.rho
        t[choice]=np.column_stack([np.atleast_1d(item.effect)[pos],np.atleast_1d(item.sd)[pos],
                                    np.repeat(result.df_residuals,len(pos))])
    assert np.isfinite(ar).all()
    return np.concatenate([t,acf(ar,lags)[:,1:]],axis=1),ar


def yw(x,y,p):
    u=np.linalg.qr(x)[0]
    r=y-u@(u.T@y)
    r-=r.mean(axis=0)
    cov=np.array([np.sum(r[:len(r)-k]*r[k:],axis=0) for k in range(p+1)]).T
    lag=np.abs(np.subtract.outer(np.arange(p),np.arange(p)))
    return np.linalg.solve(cov[:,lag],cov[:,1:,None])[:,:,0]


def smooth(values,mask,spacing):
    sigma=5./np.sqrt(8*np.log(2.))/spacing
    f=np.zeros(mask.shape+(values.shape[1],))
    f[mask]=values
    a=gaussian_filter(f,(*sigma,0.),mode="constant",cval=0.,truncate=4.)
    norm=gaussian_filter(mask.astype(float),sigma,mode="constant",cval=0.,truncate=4.)
    return a[mask]/norm[mask,None]


def stationary(x,y,phi,rho):
    # Whiten the first p samples jointly and subsequent AR innovations one
    # at a time. Compare against dense GLS in verify(). No scale pooling.
    p=phi.shape[1]
    n,d=x.shape
    data=np.empty((len(phi),n,d+1))
    data[:,:,:d]=x
    data[:,:,d]=y.T
    z=data.copy()
    for j in range(1,p+1):
        z[:,p:]-=phi[:,j-1,None,None]*data[:,p-j:n-j]
    ix=np.abs(np.subtract.outer(np.arange(p),np.arange(p)))
    lower=np.linalg.cholesky(rho[:,ix])
    z[:,:p]=np.linalg.solve(lower,data[:,:p])
    z[:,p:]/=np.sqrt(1.-np.sum(phi*rho[:,1:p+1],axis=1))[:,None,None]
    u,r=np.linalg.qr(z[:,:,:d])
    v=z[:,:,d:]
    b=np.linalg.solve(r,u.transpose(0,2,1)@v)
    se=np.linalg.norm(np.linalg.inv(r)[:,-1],axis=1)*np.linalg.norm(v-z[:,:,:d]@b,axis=(1,2))/np.sqrt(n-d)
    return np.column_stack([b[:,-1,0],se,np.full(len(se),n-d)])


def compare(x,y,ids,mask,spacing,lags):
    y=y.astype(float)
    rows=[]
    coeff=[]
    for p in [1,6]:
        out,ar=nilearn_fit(p,x,y,ids,lags)
        rows.append(out)
        coeff.append(ar)
    local=yw(x,y,6)
    ph=smooth(local,mask,spacing)[ids]
    rho=acf(ph,lags)
    valid=np.isfinite(rho).all(1)
    t=np.full((len(ids),3),np.nan)
    if valid.any():
        t[valid]=stationary(x,y[:,ids[valid]],ph[valid],rho[valid])
    rows.append(np.column_stack([t,rho[:,1:]]))
    return np.stack(rows),coeff+[ph],local[ids]

def verify():
    answer={}
    for name in TASKS:
        m=draw(name,"verification",404)
        start=time.monotonic()
        rows,coefs,raw=compare(m.x,m.y,m.ids,m.mask,m.spacing,len(m.x)-1)
        seconds=time.monotonic()-start
        assert np.isfinite(rows).all()
        # Validate raw AR coefficients with stats::ar.yw and each implied
        # correlation with stats::ARMAacf in another implementation.
        with tempfile.TemporaryDirectory() as folder:
            work=Path(folder)
            np.savetxt(work/"x.txt",m.x)
            np.savetxt(work/"y.txt",m.y[:,m.ids])
            for j,c in enumerate(coefs):
                np.savetxt(work/f"coeff{j}.txt",c)
            subprocess.run(["Rscript",str(ROOT/"supplement.R")],cwd=work,check=True)
            oracle=np.loadtxt(work/"r-coeff.txt")
            corr=np.stack([np.loadtxt(work/f"acf{k}.txt") for k in range(3)])
        e0=float(np.max(np.abs(oracle-raw)))
        e1=float(np.max(np.abs(corr-rows[:,:,3:])))
        assert e0<1.e-9 and e1<1.e-9,(e0,e1)
        errors=[]
        for j,k in enumerate(METHODS):
            for i,col in enumerate(m.ids):
                y=m.y[:,col].astype(float)
                if j==2:
                    f=np.linalg.cholesky(toeplitz(np.r_[1.,rows[j,i,3:]]))
                    z=np.linalg.solve(f,np.column_stack([m.x,y]))
                else:
                    w=np.eye(len(y))
                    for h,a in enumerate(coefs[j][i],1):
                        w-=np.eye(len(y),k=-h)*a
                    z=w@np.column_stack([m.x,y])
                x,y=z[:,:-1],z[:,-1]
                b=np.linalg.lstsq(x,y,rcond=None)[0]
                se=np.sqrt(np.linalg.inv(x.T@x)[-1,-1]/(len(x)-len(b)))*np.linalg.norm(y-x@b)
                errors.append(np.abs(rows[j,i,:3]-np.r_[b[-1],se,len(x)-len(b)]))
        e2=float(np.max(errors))
        assert e2<1.e-8,e2
        answer[name]=dict(acf=e1,coef=e0,glm=e2,map_seconds=seconds,hash=m.fingerprint())
        print(name,answer[name],flush=True)
    return answer


def source():
    return {f:digest(ROOT/f) for f in ["supplement.py","supplement.R","nilearn.lock","metrics.py",
                                       "simulation.py","public_test.py","results/candidate.json"]}


def shard(job):
    folder,group,name,start,token=job
    file=folder/f"{group}-{name}-{start:04}.npz"
    if file.exists():
        with np.load(file) as z:
            assert z["lock"].item()==token
        return False
    inputs=[]
    rows=[]
    for i in range(start,start+CHUNK):
        m=draw(name,group,i)
        a=compare(m.x,m.y,m.ids,m.mask,m.spacing,24)[0]
        rows.append(a)
        inputs.append(m.fingerprint())
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez(f,lock=token,inputs=inputs,raw=np.stack(rows))
    file.with_suffix(".tmp").replace(file)
    return True


def participant(job):
    folder,data,pair,i,token=job
    key=pair["study"]+"-"+pair["subject"]
    file=folder/(key+".npz")
    if file.exists():
        with np.load(file) as z:
            assert z["lock"].item()==token
        return False
    x,x2,mask,spacing,train,test,ids,meta=load_pair(data,pair,i)
    rows=compare(x,train,ids,mask,spacing,len(x)-1)[0]
    score=np.array([angular_loss(r[:,3:],x2,test) for r in rows])
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez(f,lock=token,meta=json.dumps(meta),loss=score,intervals=interval(rows))
    file.with_suffix(".tmp").replace(file)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--mode",choices=["verify","fit","public"],default="verify")
    a=p.parse_args()
    assert nilearn.__version__=="0.14.1"
    pin=ROOT/"results/supplement.json"
    if a.mode=="verify":
        result=dict(source=source(),version=nilearn.__version__,controls=verify(),seed=SEED,methods=METHODS)
        with pin.open("x") as f:
            f.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
    else:
        check_lock()
        assert json.loads(pin.read_text())["source"]==source()
        token=digest(pin)
        dest=a.root/"supplement"
        dest.mkdir(parents=True,exist_ok=True)
        if a.mode=="fit":
            jobs=[(dest,s,t,i,token) for s,t,count in BATCHES for i in range(0,count,CHUNK)]
            run=shard
        else:
            pairs=json.loads((ROOT/"public-pairs.json").read_text())["chosen"]
            jobs=[(dest,a.root/"public",p,i,token) for i,p in enumerate(pairs)]
            run=participant
        start=time.monotonic()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for n,done in enumerate(pool.map(run,jobs),1):
                if done and (n==1 or n%5==0 or n==len(jobs)):
                    print(n,"of",len(jobs),a.mode,round(time.monotonic()-start,2),"s",flush=True)
