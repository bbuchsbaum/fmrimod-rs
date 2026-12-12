"""Development-only screen for folded-frequency fitting grids. No calibration certificate."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.special import roots_genlaguerre,ndtr
from scipy.stats import nct
from alignment import design,laws,NAMES
from physical import Training,tail,multiplier,Library,pulse,line
from bands import GRID,LEVEL,folded
from interval import specification
from peaks import augment
from optimizer import constrain


def mesh(g,mode):
    if mode in ('original','peak','check','shoulders','five'):
        grid,_,extra=augment(g,mode)
        return grid,extra
    grid,_=specification('no_lines')
    extra=[]
    for kind,center in [('breathing',.286),('pulse',1.016)]:
        build,top,tau,_,_,span,amps=GRID[kind]
        lo,hi=folded(g.tr,center-span,center+span)
        spacing=float(mode)/(2*np.pi*tau)
        points=np.linspace(lo,hi,1+int(np.ceil((hi-lo)/spacing)))
        grid.append(build(0.,0.))
        grid.extend(build(a,float(f)) for f in points for a in amps)
        extra.extend(build(top,float(f)) for f in (points[1:]+points[:-1])/2)
    return grid,extra


def diagnostic(g,rows,adjust):
    x,w=roots_genlaguerre(24,g.d/2-1.)
    w/=w.sum()
    s=np.sqrt(2*x[:,None]/g.d)
    def power(m,h):
        out=np.zeros_like(h)
        for d in [-2.8,2.8]:
            out+=.5*((ndtr((m-h)*s+d)+ndtr((-m-h)*s-d)).T@w)
        return float(out.mean())
    baseline=power(np.zeros(1),np.full(1,g.student))
    assert abs(baseline-nct.sf(g.student,g.d,2.8)-nct.cdf(-g.student,g.d,2.8))<1.e-10
    output=[]
    for key,delta,radius,scale in rows:
        h=adjust*radius
        output.append(dict(index=key,coverage=1.-float(tail(g.d,delta,h).mean()),
                           width=float(h.mean()/g.student),loss=baseline-power(delta,h),required=scale))
    return output


def screen(i,mode,temperature=1.,learning=1024,calibration=1024):
    g=design(i)
    grid,extra=mesh(g,mode)
    rng=np.random.default_rng([4610091,i])
    lib=Library(g,grid)
    train=Training(lib,grid+extra,rng.normal(size=(g.n,learning)),temperature=temperature)
    q,diag=constrain(train,goal=LEVEL-.0005)
    if not diag['success']:
        print(i,mode,'training failed',flush=True)
        return dict(name=NAMES[i],mode=mode,temperature=temperature,diagnostics=diag)
    z=rng.normal(size=(g.n,calibration))
    # A coarse diagnostic. The independent confirmation must cover the full
    # continuous paths with fresh calibration draws and actual new outcomes.
    checkpoints=grid+extra
    for name,center in [('breathing',.286),('pulse',1.016)]:
        build,top,_,_,_,span,_=GRID[name]
        lo,hi=folded(g.tr,center-span,center+span)
        for f in np.linspace(lo,hi,21):
            checkpoints.extend(build(a,float(f)) for a in [top*.5,top])
    checks=[]
    rows=[]
    def check(label):
        m,r=lib.directions(label,z,temperature=temperature)
        h=q@r
        scale=multiplier(g.d,m,h,LEVEL)
        return m,h,scale
    for label in checkpoints:
        checks.append(check(label)[2])
    ids=[*range(5,17),*range(22,29)]
    for j in ids:
        rows.append((j,*check(laws(i)[j])))
    factor=max([1.,*checks,*[r[-1] for r in rows]])
    data=diagnostic(g,rows,factor)
    peak=max(v['loss'] for v in data)
    print(i,mode,temperature,len(grid),'factor',round(factor,4),'loss',round(peak,5),'over',sum(t['loss']>.095 for t in data),
          'cov',round(max(t['coverage'] for t in data),4),flush=True)
    return dict(name=NAMES[i],mode=mode,temperature=temperature,diagnostics=diag,labels=len(grid),
                scale=factor,maximum_loss=peak,results=data)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    i=int(sys.argv[2])
    for mode in sys.argv[3:]:
        value=screen(i,mode)
        (folder/(str(i)+'-'+mode+'.json')).write_text(json.dumps(value,allow_nan=False)+'\n')
