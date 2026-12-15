"""Run the frozen compiled-path simulation. Checkpoint by independent cell."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import stdtrit

from broader import ALPHA, matrix
from designs import CELLS,design
from diagnose import digest,correlation,weights
from runner import run,DEFAULT,ROOT,sha
from verify import CANDIDATE


def proportion(hits,n):
    if not n:
        return dict(count=0,n=0,rate=None,wilson=None)
    z=1.959963984540054
    p=hits/n
    w=z*z/n
    center=(p+w/2)/(1+w)
    h=z*np.sqrt((p*(1-p)+w/4)/n)/(1+w)
    return dict(count=int(hits),n=int(n),rate=float(p),wilson=[max(0.,center-h),min(1.,center+h)])


def metric(e,se,h,truth,unit):
    n=len(e)
    ok=np.isfinite(e)&np.isfinite(se)&(se>0)&np.isfinite(h).all(axis=1)&(h>0).all(axis=1)
    m=int(ok.sum())
    item=dict(failure=proportion(n-m,n),joint=0.,passes=False)
    if not m: return item
    err=e[ok]-truth
    sd=err.std(ddof=1)
    keep=h[ok]
    coverage=proportion(int((abs(err)<=keep[:,0]).sum()),m)
    rejection=[proportion(int((abs(err)>column).sum()),m) for column in keep.T]
    ratio=se[ok].mean()/sd
    lo,hi=coverage['wilson']
    ruled=(lo>=.93 and hi<=.97 and item['failure']['wilson'][1]<=.01)
    item.update(coverage=coverage,joint=coverage['count']/n,bias=float(err.mean()),
        sd=float(sd),mean_se=float(se[ok].mean()),se_ratio=float(ratio),
        mean_width=float(2*keep[:,0].mean()),median_width=float(2*np.median(keep[:,0])),
        rejection=rejection,observed_zero_rejection=proportion(int((abs(e[ok])>keep[:,0]).sum()),m),
        cover_delivery=bool(ruled),passes=bool(ruled and .95<=ratio<=1.05))
    if unit is not None:
        item['power']={str(a):proportion(int((abs(err+a*unit)>keep[:,0]).sum()),m)
                       for a in (1.,2.8,4.)}
    return item


def oracle(x,c,l,y):
    wx=solve_triangular(l,x,lower=True)
    q,r=np.linalg.qr(wx)
    g=np.linalg.solve(r.T,c)
    df=len(x)-len(c)
    effect,se=[np.empty(y.shape[1]) for _ in range(2)]
    for start in range(0,y.shape[1],2048):
        sl=slice(start,start+2048)
        z=solve_triangular(l,y[:,sl],lower=True)
        coeff=q.T@z
        residual=z-q@coeff
        effect[sl]=g@coeff
        se[sl]=np.linalg.norm(g)*np.sqrt(np.einsum('ij,ij->j',residual,residual)/df)
    return effect,se,np.linalg.norm(g)


def runwise(x,c,spec,y,truth,unit):
    rows=np.array(spec['rows'])
    estimates=[]
    pos=0
    for length in spec['lengths']:
        idx=(rows>=pos)&(rows<pos+length)
        col=np.any(x[idx]!=0,axis=0)
        if np.any((~col)&(c!=0)) or np.linalg.matrix_rank(x[idx][:,col])!=col.sum():
            return dict(unavailable='not estimable within every run')
        work=correlation(.51,0.,[length],rows[idx]-pos)
        g,_,_,_=weights(x[idx][:,col],c[col],work)
        estimates.append(g@y[idx])
        pos+=length
    e=np.mean(estimates,axis=0)
    se=np.std(estimates,axis=0,ddof=1)/np.sqrt(len(estimates))
    h=se[:,None]*stdtrit(len(estimates)-1,1-np.array(ALPHA)/2)
    return metric(e,se,h,truth,unit)


def simulate(cell,index,x,c,spec,delayed):
    rng=np.random.default_rng([3602112,index])
    l=np.linalg.cholesky(matrix(cell.noise,spec,cell.tr))
    n=len(x)
    y=np.empty((n,cell.n))
    for start in range(0,cell.n,2048):
        sl=slice(start,start+2048)
        dim=y[:,sl].shape
        if cell.err=='t4':
            z=rng.standard_t(4,size=dim)/np.sqrt(2.)
        elif cell.err=='outliers':
            z=rng.normal(size=dim)*np.where(rng.uniform(size=dim)<.01,10.,1.)/np.sqrt(1.99)
        else: z=rng.normal(size=dim)
        y[:,sl]=l@z
    if cell.err=='delay': y+=cell.signal*delayed[:,None]
    elif cell.err=='confound': y+=.4*x[:,-1,None]
    elif cell.signal: y+=cell.signal*(x@c)[:,None]/(c@c)
    return l,y


def calibrated(meta,values):
    table=meta['calibration']
    indices={(row[0],row[1]):j for j,row in enumerate(table)}
    ids=np.array([indices[tuple(row)] if np.isfinite(row[0]) else 0 for row in values[:,6:]])
    adjust=np.array([[s[2],*s[3]] for s in table])
    noise=values[:,1,None]*adjust[ids]
    return noise,ids


def digest_table(meta):
    table=meta.pop('calibration')
    meta['table_sha256']=sha(json.dumps(table,separators=(',',':')).encode())
    meta['risk_range']=np.array([f(np.array([row[4] for row in table]),axis=0)
                                 for f in (np.min,np.max)]).tolist()
    meta['ratio_range']=[float(f([row[5] for row in table])) for f in (min,max)]
    return meta


def one(index):
    cell=CELLS[index]
    x,c,spec,delayed=design(cell,index)
    df=len(x)-len(c)
    l,y=simulate(cell,index,x,c,spec,delayed)
    e,s,unit=oracle(x,c,l,y)
    truth=cell.signal
    if cell.err in ('confound','delay'): unit=None
    crit=stdtrit(df,1-np.array(ALPHA)/2)
    known=metric(e,s,s[:,None]*crit,truth,unit)
    out=dict(cell=asdict(cell),index=index,df=df,oracle_sd=unit,known=known,
        target_sha256=sha(y.astype('<f8',copy=False).tobytes()),
        design_sha256=sha(x.astype('<f8',copy=False).tobytes()),banks=[])
    if len(spec['lengths'])>1:
        out['runwise']=runwise(x,c,spec,y,truth,unit)
    repeats=1 if cell.arm=='stress' else 3
    for bank in range(repeats):
        seed=[3602113,index,bank]
        z=np.random.default_rng(seed).normal(size=(len(x),2048))
        result,meta=run(x,c,spec,z,y if bank==0 else y[:,:1],workers=6,cache=64<<20)
        assert meta['residual_df']==df
        if bank==0:
            values=result
            effects,model_se=values[:,:2].T
            out['conditional']=metric(effects,model_se,model_se[:,None]*crit,truth,unit)
            bad=~np.isfinite(effects)
            out['failures']=dict(degenerate=int(np.sum(bad&(values[:,7]==1))),
                                 invalid=int(np.sum(bad&(values[:,7]==2))))
            out['upper_ar']=int(np.sum(values[:,6]==.99))
        targeted,ids=calibrated(meta,values)
        np.testing.assert_allclose(result[:,2:6],targeted[:len(result)],rtol=1.e-9,atol=1.e-9,equal_nan=True)
        np.testing.assert_allclose(result[:,:2],values[:len(result),:2],atol=1.e-9,rtol=1.e-9,equal_nan=True)
        item=metric(effects,targeted[:,0],targeted[:,1:],truth,unit)
        if bank==0:
            out['selections']=np.bincount(ids[~bad],minlength=len(meta['calibration'])).tolist()
        out['banks'].append(dict(seed=seed,results=item,receipt=digest_table(meta)))
    all_results=[a['results'] for a in out['banks']]
    out['all_pass']=bool(known['passes'] and all(m['passes'] for m in all_results))
    if cell.arm=='tail':
        out['tails_pass']=[bool(all(m['rejection'][j]['wilson'][0]>=lo and m['rejection'][j]['wilson'][1]<=hi
            for m in [known,*all_results])) for j,lo,hi in [(1,.008,.012),(2,.0007,.0013)]]
    print(cell.id,cell.arm,round(known['coverage']['rate'],4),round(out['conditional']['coverage']['rate'],4),
          *(f"{m['coverage']['rate']:.4f}/{m['se_ratio']:.3f}" for m in all_results),out['all_pass'],flush=True)
    return out


def sources():
    paths=['designs.py','broader.py','confirm.py','runner.py','CONFIRMATION.md','results/matrix.json',
           '../afni-reml/calibrated/study.py','../afni-reml/reference.py']
    return dict(candidate=CANDIDATE,hashes={p:digest(ROOT/p) for p in paths},binary=digest(DEFAULT))


if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    src=sources()
    cells=[]
    for i,cell in enumerate(CELLS):
        path=dest/(cell.id+'.json')
        if path.exists():
            entry=json.loads(path.read_text())
            assert entry['sources']==src and entry['result']['index']==i
        else:
            result=one(i)
            entry={'sources':src,'result':result}
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(entry,allow_nan=False)+'\n')
            tmp.replace(path)
        cells.append(entry['result'])
    (dest/'confirmation.json').write_text(json.dumps(dict(sources=src,cells=cells),
        allow_nan=False,indent=2)+'\n')
