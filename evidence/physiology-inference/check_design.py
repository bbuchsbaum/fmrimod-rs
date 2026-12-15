"""Evaluate a frozen sensitivity interval on user-specified Gaussian noise scenarios."""
import argparse
import json
from pathlib import Path

import numpy as np

from research import Reused,read_design,signature
from physical import ROOT,Fit,digest
from receipts import array_hash,interval
from panel import M
from validate import draws,metrics


def unique(items):
    mapping={}
    for name,row in items:
        if name in mapping or not name.strip():
            raise ValueError('supply unique nonblank scenario names')
        mapping[name]=row
    return mapping


def scenarios(text):
    cases=json.loads(text,object_pairs_hook=unique)
    if not isinstance(cases,dict) or not cases:
        raise ValueError('supply a nonempty JSON object of noise scenarios')
    for label,parts in cases.items():
        if not isinstance(parts,list) or not parts:
            raise ValueError(f'empty or invalid scenario {label}')
        for part in parts:
            if (not isinstance(part,list) or len(part)!=3 or
                    any(type(v) not in (int,float) or not np.isfinite(float(v)) or v<0 for v in part)):
                raise ValueError(f'expected nonnegative [fraction, seconds, Hz] triples in {label}')
            if part[1]==0. and part[2]!=0.:
                raise ValueError('use zero frequency for white noise')
        if abs(sum(p[0] for p in parts)-1.)>1.e-10 or any(p[0]>1. for p in parts):
            raise ValueError(f'variance fractions must sum to one in {label}')
    return {k:['sum',*v] for k,v in cases.items()}


def evaluate(model,law,seed,effect):
    g=model.g
    cov=g.cov(law)
    ref=Fit(g,cov)
    y=draws(g,cov,seed)
    e,s=ref.evaluate(y)
    oracle=e,e-g.student*s,e+g.student*s,s
    known=metrics(oracle,oracle,ref.unit,effect)
    fit=metrics(interval(model,y),oracle,ref.unit,effect)
    for m in (known,fit):
        m['passes']=bool(known['coverage_pass'] and m['coverage_pass'] and m['precision_pass'])
        m['se_pass']=bool(known['coverage_pass'] and m['se_pass'])
    return dict(seed=seed,truth=law,absolute_effect=effect,unit=float(ref.unit),
                input_sha256=array_hash(y),covariance_sha256=array_hash(cov),
                methods=dict(known=known,candidate=fit))


def run(design,bank,conditions,seed,effect):
    if not __debug__:
        raise RuntimeError('enable numerical assertions')
    if effect is not None and (not np.isfinite(effect) or effect<=0):
        raise ValueError('supply a positive finite effect in units of marginal noise SD')
    with np.load(design,allow_pickle=False) as data:
        if set(data.files)!={'x','c','lengths','rows','tr'}:
            raise ValueError('design archive must contain only x, c, lengths, rows and tr')
        g=read_design(data)
    record=json.loads(bank.read_text())
    model=Reused(g,record)
    cases=scenarios(conditions.read_text())
    if seed is None:
        seed=np.random.SeedSequence().entropy
    outputs={}
    for i,(label,law) in enumerate(cases.items()):
        row=evaluate(model,law,[seed,4620090,i],effect)
        outputs[label]=row
        m=row['methods']['candidate']
        print(label,'delivered',m['success'],'of',M,end=' ')
        if 'power' in m:
            print(f"coverage {m['coverage']['rate']:.2%}  width {m['relative_width']['value']:.3f}  "
                  f"rejection at 2.8 SD {m['power']['2.8']['rejection']['rate']:.2%}",end=' ')
        print('pass' if m['passes'] else 'miss',flush=True)
    names=['check_design.py','validate.py','panel.py','VALIDATION.md','../ordinary-inference/confirm.py']
    return dict(scope='Conditional on this saved bank and the listed Gaussian cases. No empirical scanner qualification.',
                family=record['body']['family'],design=signature(g),bank_sha256=record['sha256'],
                input_sha256=digest(conditions),seed=seed,draws_per_case=M,
                sources={k:digest(ROOT/k) for k in names},versions=record['body']['versions'],
                results=outputs)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ['design','bank','scenarios','output']:
        cli.add_argument(name,type=Path)
    cli.add_argument('--seed',type=int,help='simulation seed chosen before evaluation, random by default')
    cli.add_argument('--effect',type=float,help='additional common positive effect in units of marginal noise SD')
    args=cli.parse_args()
    if args.output.exists():
        cli.error('output already exists')
    result=run(args.design,args.bank,args.scenarios,args.seed,args.effect)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['scope'])


if __name__=='__main__':
    main()
