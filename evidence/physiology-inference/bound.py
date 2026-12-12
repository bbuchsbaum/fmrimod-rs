"""An upper confidence limit on attainable power under the two specified laws."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_triangular
from scipy.special import hyp1f1
from scipy.stats import nct, chi

from physical import ROOT, fixed, slow, Fit, digest


def geometry(g, a, b):
    q = np.linalg.qr(g.x[:, :2], mode='complete')[0][:, 2:]
    assert q.shape == (158, 156) and np.linalg.norm(q.T@g.x[:, :2]) < 1.e-10
    w = solve_triangular(np.linalg.cholesky(q.T@a@q), q.T, lower=True)
    x = w@g.x[:, 2]
    rotate = np.linalg.qr(x[:, None], mode='complete')[0]
    rotate[:, 0] *= np.sign(rotate[:, 0]@x)
    w = rotate.T@w
    np.testing.assert_allclose(w@a@w.T, np.eye(156), rtol=1.e-10, atol=1.e-10)
    assert abs((w@g.x[:,2])[0] * Fit(g, a).unit-1.) < 1.e-10
    return w, w@b@w.T


def log_ratio(z, chol, delta):
    n = len(z)
    r2 = np.einsum('ij,ij->j', z, z)
    v = solve_triangular(chol, z, lower=True, check_finite=False)
    q2 = np.einsum('ij,ij->j', v, v)
    null = -np.log(np.diag(chol)).sum() - (n/2)*np.log(q2/r2)
    alt = -.5*delta**2 + np.log(hyp1f1(n/2,.5,.5*(delta*z[0])**2/r2))
    return null, alt


def verify(w, g, a, b, chol, delta):
    y = np.linalg.cholesky(a) @ np.random.default_rng(4610004).normal(size=(g.n,100))
    y += delta*Fit(g,a).unit*g.x[:, [2]]
    z = w@y
    null, alt = log_ratio(z, chol, delta)
    def reference(cov):
        model = Fit(g, cov)
        e,s = model.evaluate(y)
        quad_form = g.d*(s/model.unit)**2+(e/model.unit)**2
        return -.5*(model.offset+2*np.log(model.unit)+(g.d+1)*np.log(quad_form))
    discrepancy = float(np.max(abs(null-(reference(b)-reference(a)))))
    assert discrepancy < 1.e-9
    theta = z[0]/np.linalg.norm(z, axis=0)
    # Direct radial integration. The chi mass beyond 60 is negligible here.
    def integrate(u):
        return quad(lambda r: np.cosh(delta*r*u)*chi.pdf(r,len(z))*np.exp(-delta**2/2),
                    0.,60.,epsabs=1.e-11,epsrel=1.e-11)[0]
    ix = np.argsort(theta)[::9]
    err = max(abs(alt[j]-np.log(integrate(theta[j]))) for j in ix)
    assert err < 1.e-9
    np.testing.assert_allclose(log_ratio(z, np.eye(len(z)), 0.), 0., atol=1.e-10)
    return dict(null_log_error=discrepancy, alternative_log_error=float(err))


def study():
    g = fixed('white')
    a, b = g.cov('long'), g.cov(slow(.6))
    np.testing.assert_allclose(a, g.cov(slow(.4)), rtol=0, atol=1.e-14)
    w, cov = geometry(g, a, b)
    chol = np.linalg.cholesky(cov)
    n, delta, k, seed = 12000000, 2.8, 3.82, [4620030,0]
    checks = verify(w,g,a,b,chol,delta)
    rng = np.random.default_rng(seed)
    total = total2 = 0.
    for start in range(0,n,8192):
        z = rng.standard_normal((len(w), min(n-start,8192)))
        z[0] += delta
        null, alt = log_ratio(z, chol, delta)
        v = -np.expm1(np.minimum(0., np.log(k)+null-alt))
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        total += float(v.sum())
        total2 += float(v@v)
    upper = .05*k + total/n
    margin = np.sqrt(np.log(1000.)/(2*n))
    power = nct.sf(g.student, g.d, delta)+nct.cdf(-g.student, g.d, delta)
    return dict(draws=n,seed=seed,shift=delta,k=k,df=g.d,checks=checks,
                mean=total/n,mean_square=total2/n,dual_estimate=upper,margin=margin,
                upper_999=upper+margin,known_power=power,minimum_power=power-.10,
                sources={f:digest(ROOT/f) for f in ['bound.py','POWER.md','physical.py',
                                      '../ordinary-inference/designs.py','../afni-reml/calibrated/study.py']})


if __name__ == '__main__':
    result=study()
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['dual_estimate'], result['upper_999'], result['minimum_power'])
