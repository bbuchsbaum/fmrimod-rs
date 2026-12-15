"""Two-stage research runner. Prepare on a fixed design before observing outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from interval import Prepared,geometry
from physical import ROOT,Library,digest
from protection import Protected
from bands import FrequencyBands
from coexist import Simultaneous
from receipts import design_info,packed,sha

FILES=['research.py','interval.py','physical.py','protection.py','bands.py','coexist.py',
       'optimizer.py','receipts.py','../ordinary-inference/diagnose.py',
       '../ordinary-inference/broader.py','../afni-reml/reference.py']
FAMILIES=['fixed','population','bands','simultaneous']
SCOPE='Experimental pointwise Gaussian sensitivity interval for a single fixed contrast'


def versions():
    return dict(numpy=np.__version__,scipy=scipy.__version__,sources={p:digest(ROOT/p) for p in FILES})


def numeric(z):
    if z.dtype.kind not in 'iuf':
        raise ValueError('expected real numeric arrays')
    return z


def read_design(data):
    tr=numeric(data['tr'])
    if tr.ndim!=0:
        raise ValueError('TR must be a scalar in seconds')
    return geometry(*(numeric(data[k]) for k in ('x','c','lengths','rows')),float(tr))


def signature(g):
    # Exclude the platform-dependent condition-number diagnostic.
    # The legacy fixture also carries its simulation count in spec.
    # Only the selection at the original run boundaries identifies the geometry.
    standardized=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
    info=design_info(standardized)
    info.pop('condition')
    return info


def calibrate(g,family,seed,breath=None,heart=None):
    if not __debug__:
        raise RuntimeError('calibration requires enabled numerical assertions')
    if family not in FAMILIES:
        raise ValueError('unknown family')
    if family in ('fixed','bands'):
        if breath is None or heart is None:
            raise ValueError('prespecify both independent frequencies in Hz')
        if family=='fixed':
            return Prepared(g,seed,family,breath,heart)
        return FrequencyBands(g,seed,breath,heart)
    if breath is not None or heart is not None:
        raise ValueError('the chosen family has fixed frequency settings')
    if family=='population':
        return Prepared(g,seed,family)
    return Simultaneous(g,seed)


def freeze(fit,family,breath,heart):
    m=fit.model
    body=dict(scope=SCOPE,design=signature(fit.g),versions=versions(),family=family,breath=breath,
              heart=heart,seed=fit.receipt['seed'],grid=m.library.labels,
              q=m.critical.tolist(),factors=m.factor.tolist(),scale=m.scale,
              receipt=fit.receipt)
    return dict(body=body,sha256=sha(packed(body)))


class Reused(Prepared):
    """Rebuild GLS maps from a trusted, previously saved preparation."""

    def __init__(self,g,record):
        body=record['body']
        if record['sha256']!=sha(packed(body)):
            raise ValueError('changed preparation')
        if body['scope']!=SCOPE or body['versions']!=versions():
            raise ValueError('different source or package version')
        if body['design']!=signature(g):
            raise ValueError('design, contrast, run boundaries, retained indices or TR changed')
        self.g=geometry(g.x,g.c,g.spec['lengths'],g.spec['rows'],g.tr)
        lib=Library(self.g,body['grid'])
        self.receipt=body['receipt']
        q,a=(np.asarray(body[k],dtype=float) for k in ['q','factors'])
        scale=body['scale']
        if not (q.shape==a.shape==(lib.j,) and np.isfinite([q,a]).all()
                and np.min([q,a])>0 and np.isfinite(scale) and scale>=1.):
            raise ValueError('invalid interval coefficients')
        self.model=Protected(lib,q,scale,a,self.receipt)


def prepare_file(design,output,family,seed,breath,heart):
    with np.load(design,allow_pickle=False) as data:
        if set(data.files)!={'x','c','lengths','rows','tr'}:
            raise ValueError('design archive must contain only x, c, lengths, rows and tr')
        g=read_design(data)
    if seed is None:
        seed=np.random.SeedSequence().entropy
    fit=calibrate(g,family,seed,breath,heart)
    record=freeze(fit,family,breath,heart)
    with Path(output).open('xb') as stream:
        stream.write(packed(record)+b'\n')
    print(SCOPE)
    print('Prepared',family,'with',len(record['body']['grid']),'shapes. SHA-256',record['sha256'])


def apply_file(bank,observations,output,batch):
    record=json.loads(Path(bank).read_text())
    with np.load(observations,allow_pickle=False) as data:
        g=read_design(data)
        fitted=Reused(g,record)
        fit=fitted.apply(numeric(data['y']),batch)
    with Path(output).open('xb') as stream:
        np.savez(stream,estimate=fit.estimate,lower=fit.lower,upper=fit.upper,
                 diagnostic_se=fit.diagnostic_se,delivered=fit.delivered,
                 scope=SCOPE,bank_hash=record['sha256'],family=record['body']['family'])
    print(SCOPE)
    print('Delivered',int(fit.delivered.sum()),'of',len(fit.delivered))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare',help='calibrate from a design-only NPZ')
    prep.add_argument('design',type=Path)
    prep.add_argument('bank',type=Path)
    prep.add_argument('--family',choices=FAMILIES,required=True)
    prep.add_argument('--seed',type=int,help='independent seed fixed before outcomes, random if omitted')
    prep.add_argument('--breath',type=float,help='independently specified breathing frequency in Hz')
    prep.add_argument('--heart',type=float,help='independently specified pulse frequency in Hz')
    apply=commands.add_parser('apply',help='analyze a block with exactly the prepared design')
    apply.add_argument('bank',type=Path)
    apply.add_argument('observations',type=Path)
    apply.add_argument('intervals',type=Path)
    apply.add_argument('--batch',type=int,default=1024)
    args=parser.parse_args()
    output=args.bank if args.command=='prepare' else args.intervals
    if output.exists():
        parser.error(f'output already exists at {output}')
    if args.command=='prepare':
        prepare_file(args.design,args.bank,args.family,args.seed,args.breath,args.heart)
    else:
        apply_file(args.bank,args.observations,args.intervals,args.batch)


if __name__=='__main__':
    main()
