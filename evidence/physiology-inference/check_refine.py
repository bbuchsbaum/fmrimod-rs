"""Verify the close power comparison against a fresh calculation from the original design in R."""
from hashlib import sha256
from math import log,sqrt,isclose
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def limits(part,width):
    n=part['draws']
    risk=log(6000.)
    assert n=={1:4194304,2:33554432}[width] and len(part['mean'])==width
    for i,x in enumerate(part['mean_square']):
        assert part['mean'][i]**2<=x<=1.
        v=x+sqrt(risk/(2*n))
        margin=sqrt(2*v*risk/n)+2*width*risk/(3*n)
        assert isclose(part['second_moment_upper'][i],v,rel_tol=1.e-12)
        assert isclose(part['margin'][i],margin,rel_tol=1.e-12)
    return [x+e for x,e in zip(part['mean'],part['margin'])]


def evaluate(archive):
    data=json.loads(archive.read_text())
    for file,digest in data['sources'].items():
        assert sha(ROOT/file)==digest
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'reference.txt'
        version=subprocess.check_output(['Rscript','--vanilla',ROOT/'control.R',path],text=True).strip()
        vals=dict(line.split() for line in path.read_text().splitlines())
        r={k:float(value) for k,value in vals.items()}
        raw=sha(path)
    error=abs(r['control']-data['checks']['control'][-1])
    power_error=abs(r['oracle_power']-.10-data['power_target'])
    assert error<=1.e-9 and power_error<=1.e-9 and r['quadrature_error']<1.e-9
    first=limits(data['effect'],2)
    second=limits(data['lower'],1)[0]
    upper=[]
    for i,(k,l) in enumerate([(3.82,0.),(3.86,.023)]):
        value=.05*k-.03*l+r['control']+first[i]+l*second+1.e-8
        row=data['bounds'][i]
        assert k==row['k'] and l==row['l'] and abs(value-row['upper'])<=1.e-9
        assert (value<r['oracle_power']-.1)==row['excluded']
        upper.append(value)
    return dict(input=sha(archive),sources={f:sha(ROOT/f) for f in ('check_refine.py','control.R')},
                version=version,output_sha256=raw,reference=r,control_difference=error,
                power_difference=power_error,limits_with_R_control=upper)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    results=evaluate(Path(sys.argv[1]))
    print(results['control_difference'],results['power_difference'])
    Path(sys.argv[2]).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
