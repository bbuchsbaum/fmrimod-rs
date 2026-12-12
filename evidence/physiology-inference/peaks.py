"""Design-only candidates for the local peaks of task-related contrast variance."""
import json,sys
from pathlib import Path
from time import perf_counter
import numpy as np

from bands import basis,folded,GRID,LEVEL,B,Guard
from physical import Library,Training,Fit,pulse,line
from optimizer import constrain
from trajectories import task


def peak(g,name,center):
    fun,_,tau,_,_,span,_=GRID[name]
    a=Fit(g,g.cov(fun(0.,0.))).g
    # Amplitude in an isolated damped band projected onto the contrast
    # influence vector for the fixed, zero-line background. No target here.
    rows=np.asarray(g.spec['rows'])
    lag=np.abs(rows[:,None]-rows)
    ac=np.bincount(lag[g.same],weights=np.outer(a,a)[g.same])
    time=np.arange(len(ac))*g.tr
    ac*=np.exp(-time/tau)
    lo,hi=folded(g.tr,center-span,center+span)
    freq=np.linspace(lo,hi,1025)
    profile=np.cos(2*np.pi*np.outer(freq,time))@ac
    index=int(np.argmax(profile))
    f=float(freq[index])
    return dict(peak=f,lo=lo,hi=hi,variance=float(profile[index]),
                background=float(a@g.cov(fun(0.,0.))@a))


def augment(g,mode):
    grid,plans=basis(.286,1.016)
    anchors=[]
    for name,plan in plans.items():
        point=peak(g,name,plan['center'])
        fun,_,tau,_,_,span,amplitudes=GRID[name]
        scales={'original':[],'peak':[0.],'shoulders':[0.,-.5,.5],
                'five':[0.,-.5,.5,-1.,1.],'check':[0.]}
        if mode not in scales: raise ValueError('unknown design support')
        existing=[abs(x-round(x*g.tr)/g.tr) for x in plan['fit']]
        addition=[]
        for index in scales[mode]:
            f=point['peak']+index/(2*np.pi*tau)
            if point['lo']<=f<=point['hi'] and min(abs(f-x) for x in existing)>1.e-5:
                existing.append(f)
                addition.append(f)
                target=anchors if mode=='check' else grid
                target.extend(fun(a,float(f)) for a in amplitudes)
        plan.update(point=point,added=addition)
    return grid,plans,anchors


def investigate(g,mode):
    start=perf_counter()
    grid,plans,extra=augment(g,mode)
    lib=Library(g,grid)
    rng=np.random.default_rng([4610060,0])
    tr=Training(lib,grid+extra,rng.normal(size=(g.n,1024)))
    q,diag=constrain(tr,goal=LEVEL-.0005)
    assert diag['success']
    guard=Guard(lib,q,rng.normal(size=(g.n,1024)))
    for j,v in enumerate(grid): guard.check(g.cov(v),['fit',j])
    nodes=guard.snapshot()
    risk=[]
    for freq in np.linspace(1.,1.06,31):
        for strength in [.18,.30]:
            v=g.cov(pulse(strength,float(freq)))
            risk.append([freq,strength,guard.check(v,['pulse',freq,strength])])
    for freq in [.243,.258,.301,.320]:
        v=g.cov(line(.4,freq))
        guard.check(v,['breath',freq,.4])
    print(mode,len(grid),nodes['multiplier'],guard.snapshot()['multiplier'],guard.binding,round(perf_counter()-start,1),flush=True)
    return dict(mode=mode,plans=plans,grid=grid,extra=extra,checks=risk,nodes=nodes,full=guard.snapshot())


if __name__=='__main__':
    folder=Path(sys.argv[1])
    for mode in ['original','peak','check','shoulders','five']:
        result=investigate(task('cardiac'),mode)
        (folder/f'design-{mode}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
