"""Study a smooth fitting grid and minimize the largest mean relative width at calibration anchors."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import stdtr
from scipy.stats import t

from density import diagnostic,mesh,NAMES,laws,design,GRID,folded,Training,Library,multiplier,constrain


def minimize_worst(train,goal,limit=200):
    df=train.geom.d
    cutoff=train.geom.student
    gram=train.ratio.reshape(-1,train.lib.j)
    gram=gram.T@gram/(train.k*train.m)
    means=train.ratio.mean(axis=1)
    # Interpolated training objective only. All protection checks use the exact CDF.
    u=np.arange(0.,30.+1./1024,1./1024)
    cdf,pdf=stdtr(df,-u),t.pdf(u,df)
    def calculate(x):
        position=np.minimum(abs(x)*1024,len(u)-1.001)
        ix=position.astype(int)
        weight=position-ix
        f=cdf[ix]+weight*(cdf[ix+1]-cdf[ix])
        p=pdf[ix]+weight*(pdf[ix+1]-pdf[ix])
        return np.where(x<=0.,f,1.-f),p
    def cost(x):
        z=x[:-1]
        base=.2*(z@gram@z)+.8*x[-1]+.01*np.mean((z-1.)**2)
        return base,np.r_[.4*(gram@z)+.02*(z-1.)/len(z),.8]
    cache={}
    def evaluate(x):
        if 'x' not in cache or not np.array_equal(x,cache['x']):
            z=x[:-1]
            half=train.ratio@(z*cutoff)
            l,dl=calculate(train.shift-half)
            r,dr=calculate(-train.shift-half)
            margin=goal-(l+r).mean(axis=1)
            deriv=np.einsum('ij,ijk->ik',dl+dr,train.ratio)*(cutoff/train.m)
            cache.update(x=x.copy(),value=np.r_[margin,x[-1]-means@z],
                         jac=np.vstack([np.column_stack([deriv,np.zeros(train.k)]),
                                        np.column_stack([-means,np.ones(train.k)])]))
        return cache
    constraint=dict(type='ineq',fun=lambda x:evaluate(x)['value'],jac=lambda x:evaluate(x)['jac'])
    init=np.r_[np.ones(train.lib.j)*1.1,1.5]
    answer=minimize(cost,init,method='SLSQP',jac=True,constraints=constraint,
                    bounds=[(.35,3.5)]*train.lib.j+[(0.,None)],
                    options=dict(ftol=1.e-8,maxiter=limit))
    q=answer.x[:-1]*cutoff
    return q,dict(success=bool(answer.success),cost=float(answer.fun),max_width=float(answer.x[-1]),
                  training_risk=float(max(train.risk(q))),steps=int(answer.nit))


def compare(index,spacing,temp):
    g=design(index)
    grid,extra=mesh(g,spacing)
    lib=Library(g,grid)
    rng=np.random.default_rng([4610092,index])
    train=Training(lib,grid+extra,rng.normal(size=(g.n,1536)),temperature=temp)
    predictions=[constrain(train,goal=.0475),minimize_worst(train,goal=.0475)]
    if not all(info['success'] for q,info in predictions):
        print(index,spacing,temp,'did not converge',flush=True)
        return dict(name=NAMES[index],spacing=spacing,temp=temp,
                    status='not scored',fits=[entry[1] for entry in predictions])
    z=rng.normal(size=(g.n,1536))
    supports=grid+extra
    for name,center in [('breathing',.286),('pulse',1.016)]:
        build,top,_,_,_,span,_=GRID[name]
        for f in np.linspace(*folded(g.tr,center-span,center+span),21):
            supports.extend(build(a,float(f)) for a in [top*.5,top])
    ids=[*range(5,17),*range(22,29)]
    supplemental=[]
    if index==0:
        # Alternate frequencies near the task, including less favorable amplitudes.
        for f in np.linspace(.012,.038,7):
            supplemental.extend(GRID['pulse'][0](a,float(f)) for a in [.15,.225,.30])
    else:
        for f in np.linspace(.020,.046,7):
            supplemental.extend(GRID['pulse'][0](a,float(f)) for a in [.15,.225,.30])
    probes=[laws(index)[j] for j in ids]+supplemental
    rows=[[],[]]
    maximum=[1.,1.]
    for i,label in enumerate(supports+probes):
        m,r=lib.directions(label,z,temperature=temp)
        for k,(q,info) in enumerate(predictions):
            h=q@r
            radius=multiplier(g.d,m,h,.048)
            maximum[k]=max(maximum[k],radius)
            j=i-len(supports)
            if j>=0:
                rows[k].append((ids[j] if j<len(ids) else 100+j-len(ids),m,h,radius))
    output=[]
    for k,(q,info) in enumerate(predictions):
        data=diagnostic(g,rows[k],maximum[k])
        worst=max(v['loss'] for v in data[:19])
        extended=max(v['loss'] for v in data[19:])
        print(index,spacing,temp,k,'factor',round(maximum[k],4),'loss',round(worst,4),
              'new',round(extended,4),'cov',round(max(v['coverage'] for v in data),4),flush=True)
        output.append(dict(name=NAMES[index],spacing=spacing,temp=temp,objective=k,fit=info,scale=maximum[k],
                           loss=worst,other=extended,probes=supplemental,results=data))
    return output


if __name__=='__main__':
    dest=Path(sys.argv[1])
    i=int(sys.argv[2])
    for spacing,temp in [('1.0',1.),('1.0',1.5),('1.0',.7),('0.75',1.)]:
        ans=compare(i,spacing,temp)
        (dest/f'grid-{i}-{spacing}-{temp}.json').write_text(json.dumps(ans,allow_nan=False)+'\n')
