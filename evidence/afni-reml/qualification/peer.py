"""Independent OLS controls for output.rs and the retained-fit timing witness."""
import hashlib
import json
from pathlib import Path
import subprocess

import nilearn
from nilearn.glm.regression import OLSModel
import numpy as np
import scipy
from scipy.stats import t

root = Path(__file__).resolve().parent
paths = json.loads((root / 'paths.json').read_text())
# Basis [1,u,w] is identical to the retained span of [1,u+d*w,u-d*w].
# The slope of u is the sum of the original two slopes. It is also a
# well-conditioned route to the covariance for both near-singular fixtures.
i = np.arange(128)
u, w, z = [np.where(i & bit, -1., 1.) for bit in (1, 2, 4)]
x = np.column_stack([np.ones(128), u, w])
ols = OLSModel(x).fit(np.column_stack([.5+b*u+.25*z for b in (.043, 2.)]))
slope = ols.Tcontrast(np.array([0., 1., 0.]))
f = float(ols.Fcontrast(np.eye(3)[:2]).F[1])
p = float(2*t.sf(abs(slope.t[0]), 125))
np.testing.assert_allclose([slope.effect[0], slope.sd[0], p, f],
                           [.043, np.sqrt(.064/128), .05675221, 4250.], atol=5e-9, rtol=1e-12)
# Base R QR on the original design. Fit a nested model for each test to
# avoid forming normal equations in the nearly collinear coordinates.
r = subprocess.check_output(['Rscript', '--vanilla', '-e', """
i <- 0:127
u <- (-1)^i
w <- (-1)^(i %/% 2)
z <- (-1)^(i %/% 4)
rss <- function(x, y) sum(lm.fit(x, y, tol=1e-12)$residuals^2)
for (d in c(2^-26, 2^-28, .25)) {
    y <- .5 + (if(d==.25) 2 else .043)*u + .25*z
    full <- rss(cbind(1,u+d*w,u-d*w),y)
    if (d==.25) {
        result <- (rss(cbind(w),y)-full)/2/(full/125)
    } else {
        result <- pf((rss(cbind(1,w),y)-full)/(full/125),1,125,lower.tail=FALSE)
    }
    cat(sprintf("%.16g ",result))
}
"""], text=True)
r_values = np.fromstring(r, sep=' ')
np.testing.assert_allclose(r_values, [p,p,f], rtol=1e-10, atol=1e-7)

i = np.arange(300)
x = np.cos((i[:, None]+.5)*np.arange(32)*np.pi/300.)
y = (x[:, 1]+np.sin(i*103.))[:, None]
ols = OLSModel(x).fit(y)
checks = np.array([np.asarray(ols.Tcontrast(x[0]).t).item(),
                   np.asarray(ols.Fcontrast(x[:2]).F).item()])*250
max_error = {}
for key in ('before', 'after'):
    observed = np.array([pair[key] for pair in paths['edits']])[:, :, 2:]
    expected = np.broadcast_to(checks, observed.shape)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-10)
    max_error[key] = abs(observed-expected).max(axis=(0, 1)).tolist()
print(json.dumps(dict(nilearn=nilearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                      r_nested=r_values.tolist(), nilearn_p=p, nilearn_f=f,
                      nilearn_edit_sums=checks.tolist(), max_abs_difference=max_error,
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
