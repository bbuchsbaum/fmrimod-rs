"""Exact legacy contrast and acquisition changes holding the generating law fixed."""
import numpy as np
from physical import fixed, Geometry


def task(name):
    if name not in ('repeat4','repeat8','faster'):
        return fixed(name)
    orig = fixed('white')
    if name=='faster':
        x = orig.x.copy()
        x[:,-1] = np.sin(4.*.071*np.array(orig.spec['rows']))
        return Geometry(x,orig.c.copy(),orig.spec,orig.tr)
    copies = {'repeat4':2,'repeat8':4}[name]
    block = np.kron(np.eye(copies),orig.x[:,:2])
    x = np.column_stack((block, np.tile(orig.x[:,-1],copies)))
    c = np.eye(x.shape[1])[-1]
    spec = dict(lengths=orig.spec['lengths']*copies,
                rows=[j+180*k for k in range(copies) for j in orig.spec['rows']])
    return Geometry(x,c,spec,orig.tr)
