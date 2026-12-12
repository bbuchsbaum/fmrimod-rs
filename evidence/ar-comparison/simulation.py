"""Ground truth side of the comparison. Never import from an estimator."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter

REGIMES=("white","moderate","arma","persistent","mixed_drift","breathing",
         "near_task","order_six","pink")
POSITIONS=("interior","edge","island")
TASKS={
    "block40": (128,2.,40.,3.),
    "block28": (168,1.,28.,2.),
    "event": (240,.72,0.,2.),
    "slow": (192,3.,72.,3.),
    "homogeneous": (128,2.,40.,3.),
}
SHAPE=(21,21,3)
# Development random streams are separate from calibration and qualification.
STREAMS={"development":5122001,"calibration":5122002,"qualification":5122003,
         "transfer":5122004,"verification":5122005}


def standardized(a):
    centered=a-a.mean(axis=0)
    scale=a.std(axis=0)
    assert np.min(scale)>1.e-12
    return centered/scale


def task(n,tr,period,seed,motion=None):
    t=np.arange(n)*tr
    rng=np.random.default_rng(seed)
    h=np.arange(0.,34.,tr)
    hrf=(h/5)**5*np.exp(5-h)-(h/15)**15*np.exp(15-h)/6
    if period>0:
        stim=(t%period<period/2).astype(float)
    else:
        events=np.cumsum(rng.uniform(1.5,5.,n))
        stim=np.histogram(events,np.r_[t,t[-1]+tr])[0].astype(float)
    target=np.convolve(stim,hrf)[:n]
    # Explicit DCT regressors corresponding to periods >=128 s. All providers
    # see these columns, with no additional temporal preprocessing.
    k=np.arange(1,1+int(2*n*tr/128.))
    nuisance=np.cos(np.pi*(np.arange(n)+.5)[:,None]*k/n)
    if motion is None:
        motion=np.column_stack([rng.standard_normal(n).cumsum(),rng.standard_normal(n)])
    design=np.column_stack([np.ones(n),standardized(np.column_stack([nuisance,motion,target]))])
    assert np.linalg.matrix_rank(design)==design.shape[1] and np.linalg.cond(design)<1.e6
    return design


def design(name):
    n,tr,period,_=TASKS[name]
    return task(n,tr,period,[5123000,list(TASKS).index(name)])


def ar_acf(phi,n):
    # Stationary linear filter autocorrelation by converged impulse response.
    impulse=np.zeros(4096)
    impulse[0]=1.
    f=lfilter([1.],np.r_[1.,-np.asarray(phi)],impulse)
    assert np.max(abs(f[-n:]))<1.e-30
    result=np.fft.irfft(abs(np.fft.rfft(f,8192))**2)[:n]
    return result/result[0]


def laws(name):
    n,tr,period,_=TASKS[name]
    h=np.arange(n)
    t=h*tr
    white=(h==0).astype(float)
    def exp(tau): return np.exp(-t/tau)
    def peak(tau,hz): return exp(tau)*np.cos(2*np.pi*hz*t)
    a,b=.45,.25
    arma=np.r_[1.,(a+b)*(1+a*b)/(1+2*a*b+b*b)*a**h[:-1]]
    alias=1./(period or 23.)+.0017
    result=[white,.4**h,arma,.90**h,.60*exp(3)+.40*exp(50),
            .45*white+.30*exp(4)+.25*peak(12,.286),
            .35*white+.35*exp(5)+.30*peak(18,alias),
            ar_acf([.57,-.22,.13,-.10,.12,-.18],n),
            sum(exp(tau) for tau in np.geomspace(.2,200.,24))/24]
    if name in ("event","slow"):
        # Additional unseen mechanisms and parameter shifts for transfer.
        a,b=.74,-.29
        result=[white,(-.24)**h,np.r_[1.,(a+b)*(1+a*b)/(1+2*a*b+b*b)*a**h[:-1]],
                .96**h,.21*white+.25*exp(5)+.54*exp(85),
                .3*white+.35*exp(6)+.35*peak(7,.323),
                .30*white+.45*exp(1.7)+.25*peak(30,1./(period or 19.)-.0023),
                ar_acf([.33,.16,-.17,.08,-.05,.11,.09,-.21],n),
                .45*white+.55*sum(exp(tau) for tau in np.geomspace(.1,120.,12))/12]
    if name=="homogeneous":
        result=[.38*white+.62*exp(5.)]*len(REGIMES)
    assert len(result)==len(REGIMES)
    return np.array(result)


@lru_cache(None)
def truth(name):
    x=design(name)
    cov=np.stack([toeplitz(c) for c in laws(name)])
    factor=np.linalg.cholesky(cov)
    whitener=np.linalg.inv(factor)
    wx=whitener@x
    inv=np.linalg.pinv(wx)
    unit=np.linalg.norm(inv[:,-1],axis=1)
    return factor,whitener,wx,inv,unit


def spatial_innovations(rng,n,alpha):
    # Convolve a padded white field with separable length-three filters.
    # The crop has unit marginal variance even at its boundaries.
    u=rng.standard_normal((n,*(d+2 for d in SHAPE)))
    for axis in range(1,4):
        z=u.swapaxes(0,axis)
        u=((z[1:-1]+alpha*(z[2:]+z[:-2]))/np.sqrt(1+2*alpha**2)).swapaxes(0,axis)
    return u.reshape(n,-1)


@dataclass
class Map:
    x: np.ndarray
    tr: float
    spacing: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    truth: np.ndarray
    shifts: np.ndarray
    sd: np.ndarray
    tags: np.ndarray

    def fingerprint(self):
        h=sha256()
        for z in (self.x,self.spacing,self.mask,self.y,self.ids,self.truth,self.shifts,self.sd,self.tags):
            h.update(z.tobytes())
        return h.hexdigest()


def draw(name,stream,index):
    rng=np.random.default_rng([STREAMS[stream],list(TASKS).index(name),index])
    n,tr,_,spacing=TASKS[name]
    x=design(name)
    factor,_,_,_,unit=truth(name)
    # Random placement per independent map. The island has the law of another
    # tile, with the surrounding tile's mean intensity. No spatial labels or
    # generating parameters are supplied to any estimator.
    layout=rng.permutation(len(REGIMES))
    sites=np.indices(SHAPE).reshape(3,-1)
    tile=sites[0]//7*3+sites[1]//7
    regime=layout[tile]
    points=np.zeros((len(REGIMES),len(POSITIONS),2),int)
    for k,r in enumerate(layout):
        i,j=divmod(k,3)
        def locate(a,b,c=1): return np.ravel_multi_index((7*i+a,7*j+b,c),SHAPE)
        edge=6 if i==0 else 0
        island=layout[(k+4)%len(layout)]
        points[r,0]=[locate(3,2),locate(3,4)]
        points[r,1]=[locate(edge,2),locate(edge,4)]
        points[island,2]=[locate(1,1),locate(5,5)]
        regime[points[island,2]]=island
    # Shuffle null and active sites within each pair.
    for pair in points.reshape(-1,2):
        if rng.random()<.5: pair[:]=pair[::-1]
    ids=points.reshape(-1)
    assert len(set(ids))==len(ids)
    expected=np.repeat(np.arange(len(REGIMES)),2*len(POSITIONS))
    np.testing.assert_equal(regime[ids],expected)
    alpha=rng.choice([.12,.42]) if name not in ("event","slow") else rng.choice([.06,.57])
    z=spatial_innovations(rng,n,alpha)
    raw=np.empty_like(z)
    for k,f in enumerate(factor):
        ix=np.flatnonzero(regime==k)
        raw[:,ix]=f@z[:,ix]
    mean=rng.choice([8500.,10000.,11500.],size=len(layout))[tile]
    mean+=rng.normal(0.,140.,size=len(mean))
    scale=rng.uniform(48.,110.,size=len(mean))
    shift=np.zeros(len(mean))
    shift[ids[1::2]]=2.8*scale[ids[1::2]]*unit[regime[ids[1::2]]]
    # A nuisance trend is present in some locations. Use the standard SPM
    # threshold with a nonempty estimation pool even for null target voxels.
    drift=rng.uniform(-1.5,1.5,size=len(mean))
    y=mean+scale*(raw+x[:,[1]]*drift)+x[:,[-1]]*shift
    tags=np.column_stack([expected,np.tile(np.repeat(np.arange(3),2),len(layout)),
                          np.tile([0,1],len(ids)//2)]).astype("i4")
    return Map(x,tr,np.full(3,spacing),np.ones(SHAPE,bool),y.astype("<f4"),ids,regime[ids],
               shift[ids],scale[ids]*unit[regime[ids]],tags)


def oracle(name,item):
    _,whitener,wx,inv,_=truth(name)
    out=np.empty((len(item.ids),3))
    for k in range(len(REGIMES)):
        subset=np.flatnonzero(item.truth==k)
        y=whitener[k]@item.y[:,item.ids[subset]].astype(float)
        b=inv[k]@y
        res=y-wx[k]@b
        df=len(item.x)-item.x.shape[1]
        out[subset,0]=b[-1]
        out[subset,1]=np.linalg.norm(inv[k,-1])*np.sqrt(np.sum(res*res,axis=0)/df)
        out[subset,2]=df
    return out
