"""Fit smooth, equivariant widths and minimize expected squared relative width."""
import numpy as np
from scipy.special import stdtr, gammaln
from scipy.optimize import minimize

def constrain(train, goal=.048, reg=.02, mode='squared'):
    # Compact Gaussian quadrature is unnecessary. Cache Student CDF for the training surrogate.
    # All protection is computed independently with the direct Student CDF.
    g = train.geom
    j = train.lib.j
    base = g.student
    p = g.d
    grid = np.arange(30*1024 + 1)/1024
    cdf = stdtr(p, -grid)
    density = np.exp(gammaln((p+1)/2)-gammaln(p/2))/np.sqrt(p*np.pi)*(1.+grid**2/p)**(-.5*(p+1))
    def both(x):
        idx = np.minimum(np.abs(x)*1024., len(grid)-1.001)
        lo = idx.astype(int)
        f = idx-lo
        prob = cdf[lo]*(1-f) + cdf[lo+1]*f
        pdf = density[lo]*(1-f) + density[lo+1]*f
        return np.where(x<=0.,prob,1.-prob),pdf

    cache = {}
    def calc(z):
        if 'z' not in cache or not np.array_equal(z,cache['z']):
            r = (train.ratio@z)*base
            first, df1 = both(train.shift-r)
            second, df2 = both(-train.shift-r)
            error = goal - (first+second).mean(axis=1)
            grad = np.einsum('ijk,ij->ik',train.ratio,df1+df2)*(base/train.m)
            cache.update(z=z.copy(), error=error, gradient=grad)
        return cache
    x = train.ratio.reshape(-1,j)
    second = (x.T@x)/len(x)
    mean = x.mean(axis=0)
    def cost(z):
        if mode=='squared':
            value, gradient = z@(second@z), 2*second@z
        elif mode=='width':
            value, gradient = mean@z, mean
        elif mode=='precision':
            value, gradient = z@(second@z)-2*mean@z, 2*(second@z-mean)
        else:
            raise ValueError(mode)
        weight = reg/j
        return value+weight*((z-1)**2).sum(), gradient+2*weight*(z-1)
    common = dict(type='ineq',fun=lambda z:calc(z)['error'],jac=lambda z:calc(z)['gradient'])
    res = minimize(cost,np.full(j,1.1),method='SLSQP',jac=True,constraints=[common],
                   bounds=[(.35,3.5)]*j,options={'ftol':1.e-8,'maxiter':125})
    return base*res.x, dict(success=bool(res.success),iterations=int(res.nit),
                             cost=float(res.fun),train_worst=float(max(train.risk(base*res.x))))
