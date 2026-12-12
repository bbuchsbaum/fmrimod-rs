"""Should broader Gaussian noise also take part in selection? Development."""
import json
from pathlib import Path
import sys

import numpy as np

from broader import ALPHA, OFF, EXTRA, search, digest, train, setup


def panels(i,m):
    x,_,spec=setup(i)
    c=np.array([0.,0.,1.])
    g=search()
    grid=g+EXTRA[:10]
    tests=grid+OFF+EXTRA[10:]
    rng=np.random.default_rng([3512008,i])
    cal=train(x,c,spec,grid,grid,rng.normal(size=(len(x),m)))
    evaluation=train(x,c,spec,grid,tests,rng.normal(size=(len(x),m)))
    model=cal.fit()
    stats=evaluation.assess(*model)
    risk=np.array(stats['size'])
    print(i,'crossings',stats['crossings'],'grid ranges',risk[:len(g)].min(axis=0),risk[:len(g)].max(axis=0),
          'extra',np.round(risk[len(g):len(grid),0],3),'off',np.round(risk[len(grid):,0],3),flush=True)
    return dict(i=i,m=m,inputs=tests,grid=grid,results=stats)


if __name__=='__main__':
    report=dict(script=digest(Path(__file__)),broader=digest(Path(__file__).with_name('broader.py')),panels=[])
    for i in [0,8,9,6,7]:
        report['panels'].append(panels(i,int(sys.argv[2])))
        Path(sys.argv[1]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
