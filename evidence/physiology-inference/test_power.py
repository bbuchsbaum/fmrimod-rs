"""Numerical checks of the design-only diagnostic, including changes of basis."""
from pathlib import Path
import sys
import json
import tempfile
import subprocess

import numpy as np
from scipy.special import hyp1f1
from scipy.stats import t,nct
from scipy.integrate import quad

from physical import ROOT,digest,slow
from bound import geometry as original,log_ratio
from power_screen import transform,assess,SHIFT
from interval import geometry
from trajectories import task
from checks import fixture,close
from test_runner import inputs


def known_identity(g):
    # When A=B the most powerful invariant two-sided rejection is the
    # usual t test. Integrate the optimum dual in t coordinates.
    df=g.d
    q=df+1
    cut=t.ppf(.975,df)
    def relative(x):
        return np.exp(-SHIFT**2/2)*hyp1f1(q/2,.5,.5*SHIFT**2*x*x/(df+x*x))
    k=relative(cut)
    value,err=quad(lambda x:(relative(x)-k)*t.pdf(x,df),cut,np.inf,epsabs=1.e-12,epsrel=1.e-12)
    expected=nct.sf(cut,df,SHIFT)+nct.cdf(-cut,df,SHIFT)
    assert err<1.e-10
    return close(.05*k+2*value,expected,1.e-10)


def check():
    g=fixture()
    a,b=g.cov(slow(.15)),g.cov(slow(.40))
    w,l=transform(g,a,b)
    rng=np.random.default_rng(4610056)
    basis=np.eye(4)+.1*rng.normal(size=(4,4))
    changed=geometry(g.x@basis,basis.T@g.c,g.spec['lengths'],g.spec['rows'],g.tr)
    w2,l2=transform(changed,a,b)
    obs=rng.normal(size=(g.n,512))
    ratios=log_ratio(w@obs,l,SHIFT)
    equivalent=close(ratios,log_ratio(w2@obs,l2,SHIFT),1.e-9)
    # The only tested effect remains unchanged after adding arbitrary nuisance.
    change=rng.normal(size=(4,512))
    change-=np.outer(g.c,g.c@change)/(g.c@g.c)
    shift=close(ratios,log_ratio(w@(obs+g.x@change),l,SHIFT),1.e-9)
    one=geometry(np.ones((16,1)),[1.],[16],list(range(16)),2.)
    assert transform(one,np.eye(16),np.eye(16))[0].shape==(16,16)
    legacy=task('white')
    old_a=legacy.cov(slow(0.))
    old_b=legacy.cov(slow(.25))
    prev,cov=original(legacy,old_a,old_b)
    new,chol=transform(legacy,old_a,old_b)
    x=rng.normal(size=(legacy.n,512))
    old=close(log_ratio(prev@x,np.linalg.cholesky(cov),SHIFT),log_ratio(new@x,chol,SHIFT),1.e-9)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)
        np.savez(path/'design.npz',**inputs(legacy))
        subprocess.run([sys.executable,ROOT/'power_screen.py','design.npz','answer.json',
                        '--alternative','0','--null','.25','--seed','4610057'],cwd=path,check=True)
        screen=json.loads((path/'answer.json').read_text())
        assert all(r['status']=='excluded' for r in screen['results'])
    equal=assess(g,.15,.15,50000,4610058)
    assert all(r['status']=='inconclusive' for r in equal['results'])
    return dict(reparameterization=equivalent,nuisance=shift,legacy=old,screen=screen,
                identical_shapes=equal,analytic_error=max(map(known_identity,[legacy,g,one])),
                sources={p:digest(ROOT/p) for p in ['test_power.py','test_runner.py','power_screen.py',
                    'bound.py','checks.py','trajectories.py','../ordinary-inference/designs.py',
                    '../afni-reml/calibrated/study.py']})


if __name__=='__main__':
    record=check()
    print(record['analytic_error'],record['legacy'])
    Path(sys.argv[1]).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
