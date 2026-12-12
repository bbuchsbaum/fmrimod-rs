"""Compare the two frozen objectives in FOLDED.md on independent simulation draws."""
from pathlib import Path
import sys
import json

import numpy as np

from folded_cal import train,geometry,METHODS,CENTERS,GRID
from folded_check import FILES
from alignment import design as earlier_design
from alignment import TRUTHS,OFFSETS
from designs import hrf,covariates,retained
from physical import ROOT,Fit,Library,pulse,digest
from receipts import design_info,packed,array_hash,checkpoint,execute,sources
from validate import metrics,draws,M,BLOCK


NAMES=['cardiac','transfer30','transfer28']
PERIODS=[40.,30.,28.]
OLD=[*range(5,17),*range(22,29)]
NEW=list(range(29,45))
SOURCES=FILES+['alignment.py','ALIGNMENT.md','BANDS.md','peaks.py','trajectories.py',
               'band_study.py','panel.py','validate.py','folded_study.py','results/folded_checks.json']


def design(index):
    if index<2:
        return earlier_design(index)
    if index!=2:
        raise ValueError('invalid design')
    n=224
    tr=1.
    rng=np.random.default_rng([4620103,index])
    z=covariates(n,tr,'motion',rng)
    rows=retained(n,'scatter',rng)
    rows=rows[rows>=4]
    on=(np.arange(n)%28<14).astype(float)
    reg=np.convolve(on,hrf(tr))[:n]
    x=np.column_stack((z,reg/np.max(abs(reg))))[rows]
    return geometry(x,np.eye(x.shape[1])[-1],[n],rows,tr)


def scenarios(index):
    period=PERIODS[index]
    laws=TRUTHS+[pulse(.30,1.+1./period+off) for off in OFFSETS]
    for j,(name,center) in enumerate(CENTERS.items()):
        rng=np.random.default_rng([4620104,index,j])
        build,maximum,_,_,_,span,_=GRID[name]
        freq=center-span+2.*span*(np.arange(8)+rng.random(8))/8.
        amplitudes=rng.permutation(maximum*(np.arange(8)+rng.random(8))/8.)
        laws.extend(build(float(a),float(f)) for a,f in zip(amplitudes,freq))
    return laws


def prepare(args):
    directory,index,bank,src=args
    key=NAMES[index]+'-'+str(bank)
    def progress(*info):
        print(key,*info,flush=True)
    return checkpoint(directory,key,src,lambda:train(design(index),[4620100,index,bank],progress))


def apply(lib,banks,y):
    # All banks and objectives have identical fitting shapes and weights.
    # Compute the base projection only once per batch and retain all endpoints.
    coefficients=[]
    factors=[]
    for b in banks:
        assert packed(lib.labels)==packed(b['grid'])
        coefficients.extend(np.array(b['critical'])*np.array(b['guard']['scales'])[:,None])
        factors.append(b['factors'])
    est=np.empty(M)
    widths=np.empty((len(coefficients),M))
    diagnostic=np.empty((len(banks),M))
    transform=np.vstack([coefficients,factors])
    for start in range(0,M,BLOCK):
        segment=slice(start,start+BLOCK)
        a=y[:,segment]
        scale=np.max(abs(a),axis=0)
        center,features=lib.project(a/scale)
        estimates=(transform@features)*scale
        est[segment]=center*scale
        widths[:,segment]=estimates[:len(coefficients)]
        diagnostic[:,segment]=estimates[len(coefficients):]
    return est,widths,diagnostic


def score(args):
    directory,i,banks,src=args
    name=NAMES[i]
    def study():
        g=design(i)
        lib=Library(g,banks[0]['grid'])
        rows=[]
        for j,law in enumerate(scenarios(i)):
            seed=[4620101,i,j]
            v=g.cov(law)
            oracle=Fit(g,v)
            y=draws(g,v,seed)
            e,se=oracle.evaluate(y)
            ref=e,e-g.student*se,e+g.student*se,se
            known=metrics(ref,ref,oracle.unit)
            point,half,sd=apply(lib,banks,y)
            fitted=dict(known=known)
            for bank,rec in enumerate(banks):
                for pos,label in enumerate(METHODS):
                    radius=half[bank*len(METHODS)+pos]
                    m=metrics((point,point-radius,point+radius,sd[bank]),ref,oracle.unit)
                    m['prepared']=rec['optimizer'][pos]['success']
                    m['passes']=bool(m['precision_pass'] and m['coverage_pass'] and known['coverage_pass'])
                    m['se_pass']=bool(m['se_pass'] and known['coverage_pass'])
                    m['accepted']=bool(m['prepared'] and m['passes'])
                    fitted[label+str(bank)]=m
            known['passes']=bool(known['coverage_pass'] and known['precision_pass'])
            known['prepared']=True
            known['accepted']=known['passes']
            rows.append(dict(seed=seed,index=j,truth=law,unit=float(oracle.unit),
                             covariance_sha256=array_hash(v),input_sha256=array_hash(y),methods=fitted))
            del y
            print(name,j+1,'of 45',flush=True)
        return dict(name=name,geometry=design_info(g),preparation=banks,results=rows)
    return checkpoint(directory,name,src,study)


def main(directory,n):
    src=sources(SOURCES)
    checked=json.loads((ROOT/'results/folded_checks.json').read_text())
    assert all(digest(ROOT/f)==sha for f,sha in checked['sources'].items())
    jobs=[(directory,i,k,src) for k in range(2) for i in range(3)]
    plans=execute(directory,prepare,jobs,n)
    targets=[(directory,i,[plans[i],plans[i+3]],src) for i in range(3)]
    results=execute(directory,score,targets,n)
    report=dict(sources=src,workers=n,panel={v['name']:v for v in results})
    (directory/'folded.json').write_bytes(packed(report)+b'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
