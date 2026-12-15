"""Additional, separately frozen dual with a modest change to the short time scale."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import nct

from bound import geometry, verify, log_ratio
from physical import ROOT, fixed, digest, slow


def sensitivity():
    g = fixed('white')
    a, b = g.cov('long'), g.cov(slow(.60, 2.75, 50.))
    w, cov = geometry(g, a, b)
    chol = np.linalg.cholesky(cov)
    delta, k, n, seed = 2.8, 3.82, 4000000, [4620030, 1]
    checks = verify(w, g, a, b, chol, delta)
    rng = np.random.default_rng(seed)
    total = total2 = 0.
    for start in range(0, n, 8192):
        z = rng.standard_normal((len(w), min(n-start, 8192)))
        z[0] += delta
        null, alt = log_ratio(z, chol, delta)
        v = -np.expm1(np.minimum(0., np.log(k)+null-alt))
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        total += float(v.sum())
        total2 += float(v@v)
    est = .05*k + total/n
    margin = np.sqrt(np.log(1000.)/(2*n))
    power = nct.sf(g.student,g.d,delta) + nct.cdf(-g.student,g.d,delta)
    names = ['bound.py','POWER.md','physical.py','sensitivity.py','VALIDATION.md',
             '../ordinary-inference/designs.py','../afni-reml/calibrated/study.py']
    return dict(draws=n, seed=seed, shift=delta, k=k, df=g.d, checks=checks,
                null=slow(.60, 2.75, 50.), alternative=slow(.40),
                mean=total/n, mean_square=total2/n, dual_estimate=est, margin=margin,
                upper_999=est+margin, known_power=power, minimum_power=power-.10,
                sources={f:digest(ROOT/f) for f in names})


if __name__ == '__main__':
    result = sensitivity()
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['dual_estimate'],result['upper_999'],result['minimum_power'])
