"""Small end-to-end identities and independent controls for the decision code."""
import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import norm

import metrics as m


def check():
    rng=np.random.default_rng(471161)
    true=.7**np.arange(85)
    data=np.r_[1.,.4,81.,true[1:25]]
    np.testing.assert_allclose(m.acf_loss(data,true),0.)
    assert abs(m.forecast_loss(data[None],true)[0])<1e-14
    blank=data.copy()
    blank[3:]=0.
    np.testing.assert_allclose(m.forecast_loss(blank[None],true),.49/.51,atol=1e-12)
    invalid=data.copy()
    invalid[3]=-1.1
    assert np.isnan(m.forecast_loss(invalid[None],true)).all()
    bad=np.vstack((data,blank,invalid))
    bad[2,8]=np.nan
    assert np.isnan(m.acf_loss(bad,true)[-1])
    n=85
    x=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
    y=rng.normal(size=(n,8))
    u=np.linalg.qr(x,mode="complete")[0][:,4:]
    z=u.T@y
    c=u.T@toeplitz(true)@u
    ref=(np.linalg.slogdet(c)[1]/len(c)+np.log((z*np.linalg.solve(c,z)).sum(axis=0)/(z*z).sum(axis=0)))/2
    acf=np.tile(true[1:],(8,1))
    np.testing.assert_allclose(m.angular_loss(acf,x,y),ref,atol=1e-11)
    np.testing.assert_allclose(m.angular_loss(acf,x,-5*y+x@rng.normal(size=(4,8))),ref,atol=1e-11)
    y[:,0]=x[:,0]
    assert np.isnan(m.angular_loss(acf,x,y)[0])
    y=rng.normal(size=(5000,1,1,1,2,2))
    y[...,0]=0.
    y[...,1]=1.
    y[:250,...,0]=2.
    y[300:320,...,1]=np.nan
    valid,covered,reject=m.evaluate(y,0.)
    assert np.all(covered.sum(axis=0)==4730)
    assert np.all(reject.sum(axis=0)==250)
    assert m.qualified(valid,covered)[0].all()
    assert (m.threshold(y)==2.).all()
    assert not m.adjusted_rejection(y,m.threshold(y)).any()
    y[320:390,...,1]=np.nan
    assert not m.qualified(*m.evaluate(y,0.)[:2])[0].any()
    assert abs(m.wilson(np.array(0.),5000)[2]-norm.ppf(.975)**2/(5000+norm.ppf(.975)**2))<1e-12
    a,b=rng.normal(size=(2,600))
    np.testing.assert_allclose(m.combined(a,b)[0],np.mean([a,b]))
    np.testing.assert_allclose(m.combined(a,a)[1],
        a.mean()-m.t.ppf(.975,1198)*a.std(ddof=1)/np.sqrt(1200))
    assert (m.ci(np.ones(12))==1.).all()


if __name__=="__main__":
    check()
    print("Independent loss, interval, missing fit and decision checks passed")
