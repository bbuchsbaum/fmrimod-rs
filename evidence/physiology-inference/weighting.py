"""Development only. Compare protected widths with different fitting objectives."""
import sys,json,numpy as np
from pathlib import Path
from physical import Fit,slow,Library,Training,tail
from interval import specification
from protection import anchors,SLACK
from trajectories import task

TEST=[(0.,0.),(.4,0.),(.95,0.),'long','resp','pink','fractional',slow(.3),slow(.45),slow(.6)]
OPTIONS=['all','target','primary','compromise','low','controls']
def pilot(mode,exponent):
    g=task('white')
    grid,paths=specification(mode)
    rng=np.random.default_rng([4610032,0])
    lib=Library(g,grid)
    z=rng.normal(size=(g.n,1024))
    truth=grid+['long']
    temp=float(exponent)
    train=Training(lib,truth,z,temperature=temp)
    # Weight just the objective. Keep all constraints.
    from scipy.optimize import minimize
    from scipy.special import gammaln,stdtr
    j=len(grid)
    base=g.student
    p=g.d
    t=np.arange(30*1024+1)/1024
    cdf=stdtr(p,-t)
    density=np.exp(gammaln((p+1)/2)-gammaln(p/2))/np.sqrt(p*np.pi)*(1.+t*t/p)**(-.5*(p+1))
    def both(x):
        idx=np.minimum(np.abs(x)*1024.,len(t)-1.001)
        lo=idx.astype(int); f=idx-lo
        prob=cdf[lo]*(1-f)+cdf[lo+1]*f
        pdf=density[lo]*(1-f)+density[lo+1]*f
        return np.where(x<=0.,prob,1.-prob),pdf
    def optimize(key):
        weight=np.zeros(len(truth))
        if key=='target': weight[-1]=1.
        if key=='primary': weight[[0,1,5,-1]]=[.2,.15,.05,.6]
        if key=='all': weight[:]=1./len(truth)
        if key=='compromise': weight[[0,1,5,-1,19,20]]=[.2,.18,.08,.32,.1,.12]
        if key=='low': weight[[0,1,-1]]=[.05,.025,.925]
        if key=='controls': weight[[0,1,5,-1]]=.25
        mat=np.einsum('ijk,ijl,i->kl',train.ratio,train.ratio,weight,optimize=True)/train.m
        def cost(x):
            y=mat@x
            return x@y+.001*np.sum((x-1)**2), 2*y+.002*(x-1)
        cache={}
        def calc(x):
            if 'x' not in cache or not np.array_equal(x,cache['x']):
                radii=train.ratio@(base*x)
                a,b=both(train.shift-radii)
                c,d=both(-train.shift-radii)
                error=.048-(a+c).mean(axis=1)
                jac=np.einsum('ijk,ij->ik',train.ratio,b+d)*(base/train.m)
                cache.update(x=x.copy(),error=error,jac=jac)
            return cache
        cons=[dict(type='ineq',fun=lambda x:calc(x)['error'],jac=lambda x:calc(x)['jac'])]
        res=minimize(cost,np.full(j,1.1),jac=True,method='SLSQP',constraints=cons,
                     bounds=[(.2,4.)]*j,options=dict(ftol=1.e-8,maxiter=125))
        if not res.success: print('bad',res.message)
        return res.x*base
    q=np.stack([optimize(key) for key in OPTIONS])
    cal=rng.normal(size=(g.n,1536))
    factors=np.ones(len(q))
    from physical import multiplier
    for key,cov,parts in anchors(g,grid,paths,SLACK):
        if cov is None: continue
        d,a=lib.directions(cov,cal,temperature=temp)
        h=q@a
        for k in range(len(q)):
            if tail(g.d,d,h[k]*factors[k]).sum()>(len(d)+1)*.0485-1:
                factors[k]=max(factors[k],multiplier(g.d,d,h[k],.0485))
    ans=[]
    for name in TEST:
        v=g.cov(name)
        f=Fit(g,v)
        y=np.linalg.cholesky(v)@rng.normal(size=(g.n,14000))
        center,proj=lib.project(y,temperature=temp)
        rad=(factors[:,None]*q)@proj
        ans.append(np.array([(abs(center)<=rad).mean(axis=1),rad.mean(axis=1)/(f.unit*g.student*g.c4),
                             (abs(center+2.8*f.unit)>rad).mean(axis=1)]))
    print(mode,temp,'power',np.round(np.array(ans)[:,2].T[:,:7],3),flush=True)
    return dict(mode=mode,temp=temp,q=q.tolist(),scale=factors.tolist(),results=np.array(ans).tolist())

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for mode in ['cap45','fixed']:
        for temp in [1.,1.5,2.,.65,3.]:
            ans=pilot(mode,temp)
            (folder/f'reweight-{mode}-{temp}.json').write_text(json.dumps(ans,allow_nan=False)+'\n')
