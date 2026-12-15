"""Diagnostic on fresh targets with nested banks of 1999 and 9999 draws."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import study
from reference import correlation, dense_fit, encode


def run(panel, rust, out):
    study.N = 20000
    x,truth,spec = study.setup(panel)
    pair = (.94,.10) if panel==12 else study.PAIRS[panel]
    sigma = correlation(*pair,spec['lengths'],spec['rows'])
    seed = 12122030
    def stream(i):
        return np.random.default_rng([seed,panel,i])
    y = np.linalg.cholesky(sigma)@stream(0).standard_normal((len(x),study.N))+x[:,2,None]*truth
    bank = stream(3).standard_normal((len(x),9999))
    known = dense_fit(x,y,sigma,[study.C],(0,1))['tests'][0]
    se = known['se'][0]
    result = dict(panel=panel,seed=seed,pair=pair,truth=truth,spec=spec,script_sha256=study.digest(Path(__file__)),
                  rust_sha256=study.digest(rust),known=study.assess(known['effect'][0],se,
                  study.t.ppf(.975,len(x)-3)*se,truth,{}))
    assert result['known']['passes']
    for n in (1999,9999):
        data = b''.join(a.astype('<f8',copy=False).tobytes() for a in (x,y,bank[:,:n]))
        raw = subprocess.check_output([rust,json.dumps(dict(spec,bootstrap_only_draws=n))],input=data)
        record = json.loads(raw)
        entries = record['bootstrap']
        failures = dict(Counter(v for v in entries if isinstance(v,str)))
        ok = [v[0] for v in entries if isinstance(v,list)]
        e,s,k,lo,hi,p = np.asarray(ok).reshape(-1,6).T
        assert ((p>.05)==((lo<=0)&(hi>=0))).all()
        values = study.assess(e,s,k*s,truth,failures)
        values.update(seconds=record['seconds'][2],pairs=record['pairs'],
                      mean_critical=float(k.mean()),input_sha256=hashlib.sha256(data).hexdigest(),
                      output_sha256=hashlib.sha256(raw).hexdigest())
        result[str(n)] = values
        print(panel,n,values['coverage'],values['wilson'],values['seconds'],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/f'{panel}.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=encode)+'\n')


if __name__=='__main__':
    for i in sys.argv[3:]:
        run(int(i),Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
