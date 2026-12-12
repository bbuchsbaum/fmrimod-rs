"""Development check of possible single-null obstructions on the missed pulse case."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import nct
from alignment import design,laws
from physical import pulse
from power_screen import transform,pilot,log_likelihood_ratios


def screen(i):
    g=design(i)
    rng=np.random.default_rng([4610090,i])
    a=g.cov(laws(i)[10])
    exact=nct.sf(g.student,g.d,2.8)+nct.cdf(-g.student,g.d,2.8)
    rows=[]
    for f in [1.022,1.024,1.025,1.026,1.028,1.03,1.032,1.033333,1.034,1.035,1.036,1.038]:
        _,ch=transform(g,a,g.cov(pulse(.30,f)))
        k=pilot(rng,ch)[0]
        likelihood=log_likelihood_ratios(rng,ch,16384)
        estimate=.05*k+np.maximum(1.-k*np.exp(likelihood),0.).mean()
        rows.append(dict(frequency=f,k=float(k),estimate=float(estimate)))
    return dict(design=i,reference=float(exact),exploratory=rows)


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps([screen(i) for i in [0,1]],indent=2,allow_nan=False)+'\n')
