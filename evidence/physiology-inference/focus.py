"""Sensitivity to prioritizing precision under a specified drift mixture."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from physical import Library,Training,Fit
from protection import Protected,protect
from interval import Prepared,geometry,specification
from trajectories import task
from panel import CELLS,COMPONENTS
from receipts import sources,packed,checkpoint,execute,interval,design_info,array_hash
from validate import metrics,draws

NAMES=['white','respiratory']
MODES=['fixed','cap45']
SOURCES=['panel.py','trajectories.py','validate.py','FOCUS.md','focus.py']


def optimize(train):
    j=train.lib.j
    d=train.geom.d
    base=train.geom.student
    weight=np.zeros(len(train.labels))
    for label,w in [((0.,0.),.2),((.4,0.),.15),((.95,0.),.05),('long',.60)]:
        weight[train.labels.index(label)]=w
    mat=np.einsum('ijk,ijl,i->kl',train.ratio,train.ratio,weight,optimize=True)/train.m
    normalizer=np.exp(gammaln((d+1)/2)-gammaln(d/2))/np.sqrt(d*np.pi)

    def cost(x):
        a=mat@x
        return x@a+.001*((x-1.)**2).sum(),2*a+.002*(x-1.)

    def slack(x):
        return .048-train.risk(base*x)

    def density(x):
        return normalizer*(1.+x*x/d)**(-.5*(d+1))

    def jac(x):
        rad=train.ratio@(base*x)
        pdf=density(train.shift-rad)+density(-train.shift-rad)
        return np.einsum('ijk,ij->ik',train.ratio,pdf)*(base/train.m)

    cons=dict(type='ineq',fun=slack,jac=jac)
    out=minimize(cost,np.full(j,1.1),jac=True,method='SLSQP',constraints=[cons],bounds=[(.2,4.)]*j,
                 options=dict(ftol=1.e-9,maxiter=175))
    worst=float(max(train.risk(base*out.x)))
    if not out.success or not np.isfinite(out.x).all() or worst>.0480001:
        raise ArithmeticError(f'optimization failure {out.message}, maximum training tail {worst}')
    return out.x*base,dict(success=bool(out.success),cost=float(out.fun),iterations=int(out.nit),
                           train_worst=worst,objective_weights=weight.tolist())


class Focused(Prepared):
    def __init__(self,g,seed,mode):
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        grid,paths=specification(mode)
        lib=Library(self.g,grid)
        children=np.random.SeedSequence(seed).spawn(2)
        z,noise=[np.random.default_rng(s).normal(size=(g.n,4096)) for s in children]
        training=Training(lib,grid+['long'],z)
        q,diag=optimize(training)
        a=training.factors()
        scale,receipt=protect(lib,paths,q,noise)
        self.receipt=dict(receipt,seed=seed,mode=mode,grid=grid,training=z.shape[1],
                          optimizer=diag,multipliers=q.tolist(),factors=a.tolist())
        self.model=Protected(lib,q,scale,a,self.receipt)


def study(i):
    name=NAMES[i]
    g=task(name)
    models={}
    prep={}
    for mode in MODES:
        for bank in [None,0,1]:
            key=mode if bank is None else f'{mode}_focus{bank}'
            start=perf_counter()
            fit=(Prepared(g,[4620052,i],mode) if bank is None else Focused(g,[4620050,i,bank],mode))
            models[key]=fit
            prep[key]=dict(fit.receipt,seconds=perf_counter()-start)
            print(name,key,'ready',flush=True)
    results={}
    for j,label in enumerate(CELLS[name]):
        seed=[4620051,i,j]
        v=g.cov(COMPONENTS[label])
        f=Fit(g,v)
        y=draws(g,v,seed)
        e,s=f.evaluate(y)
        ref=(e,e-g.student*s,e+g.student*s,s)
        known=metrics(ref,ref,f.unit)
        scores={'known':known}
        for key,model in models.items():
            scores[key]=metrics(interval(model,y),ref,f.unit)
        for row in scores.values():
            row['passes']=bool(row['coverage_pass'] and row['precision_pass'] and known['coverage_pass'])
            row['se_pass']=bool(row['se_pass'] and known['coverage_pass'])
        results[label]=dict(seed=seed,truth=COMPONENTS[label],unit=float(f.unit),methods=scores,
                            covariance_sha256=array_hash(v),input_sha256=array_hash(y))
        del y
        print(name,j+1,'of',len(CELLS[name]),flush=True)
    return dict(name=name,geometry=design_info(g),preparation=prep,results=results)


def job(args):
    out,i,src=args
    return checkpoint(out,NAMES[i],src,lambda:study(i))


def main(out,n):
    src=sources(SOURCES)
    records=execute(out,job,[(out,i,src) for i in range(len(NAMES))],n)
    (out/'focus.json').write_bytes(packed(dict(sources=src,workers=n,panel={r['name']:r for r in records}))+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
