"""Peak-augmented frequency bands for one prespecified design. Research only."""
from time import perf_counter

import numpy as np

from bands import Guard, B, LEVEL, GRID, latent, partition
from peaks import augment
from interval import Prepared, geometry
from physical import Training, Library, slow
from optimizer import constrain
from protection import Protected


class DesignBands(Prepared):
    """Add one knot per band from the fixed contrast before drawing the two banks."""

    def __init__(self,g,seed,progress=None):
        start=perf_counter()
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        g=self.g
        grid,plans,_=augment(g,'peak')
        lib=Library(g,grid)
        children=np.random.SeedSequence(seed).spawn(2)
        training,cal=[np.random.default_rng(st).normal(size=(g.n,n)) for st,n in zip(children,(1536,B))]
        train=Training(lib,grid,training)
        q,diag=constrain(train,goal=LEVEL-.0005)
        if not diag['success'] or not np.isfinite(q).all() or (q<=0.).any():
            raise ArithmeticError('preliminary width fit failed')
        a=train.factors()
        guard=Guard(lib,q,cal)
        for i,label in enumerate(grid):
            guard.check(g.cov(label),['fit',i])
        drift=guard.track(g.cov(slow(0.)),g.cov(slow(.6)),'drift',0.)
        levels={}
        for level in ('discrete','typical','wide'):
            for name,plan in plans.items():
                build,w,_,_,inner,outer,_=GRID[name]
                if level=='discrete':
                    plan['latent']=latent(g,name)
                    points,spent=plan['fit']+plan['added'],0.
                else:
                    width=inner if level=='typical' else outer
                    points,spent=partition(g.tr,plan['center'],width,plan['latent'])
                left=g.cov(build(0.,0.))
                tracks=[]
                for i,f in enumerate(points):
                    tracks.append(guard.track(left,g.cov(build(w,float(f))),name,float(f)))
                    if progress and ((i+1)%40==0 or i+1==len(points)):
                        progress(level,name,i+1,len(points),guard.count)
                plan[level]=dict(tracks=tracks,frequency_margin=spent)
            levels[level]=dict(guard.snapshot(),seconds=perf_counter()-start)
        self.receipt=dict(seed=seed,grid=grid,plans=plans,levels=levels,drift=drift,
                          training=1536,calibration=B,optimizer=diag,critical=q.tolist(),factors=a.tolist())
        self.model=Protected(lib,q,guard.worst,a,self.receipt)
