"""Log development performance. Never opens a calibration or held-out shard."""
import json
from pathlib import Path
import sys
import numpy as np

from native import ROOT,digest
from metrics import METHODS,acf_loss,forecast_loss,interval
from simulation import laws,REGIMES,POSITIONS
from rust import BINARY


def summarize(base,task):
    file="development-"+task+"-0100.npz"
    a,b=[base/d/file for d in ("native-dev","rust-development")]
    with np.load(a) as f,np.load(b) as g:
        np.testing.assert_array_equal(f["inputs"],g["inputs"])
        assert g["lock"].item()==digest(BINARY)
        raw=np.concatenate((f["raw"],g["raw"]),axis=1)
        shift=g["shift"]
        known=g["known"]
        inputs=f["inputs"].tolist()
    assert len(raw)==25
    truth=np.repeat(laws(task),6,axis=0)
    score=acf_loss(raw,truth)
    prediction=forecast_loss(raw,truth)
    estimates=interval(raw)
    results={}
    for j,name in enumerate(METHODS):
        e=score[:,j].reshape(len(score),9,3,2)
        ci=estimates[:,j]
        results[name]=dict(mse=float(np.nanmean(e)),prediction=float(np.nanmean(prediction[:,j])),
            failed=int(np.isnan(e).sum()),width=float(np.nanmean(ci[:,:,1])/interval(known)[:,:,1].mean()),
            coverage=float(np.mean(abs(ci[:,:,0]-shift)<=ci[:,:,1])),
            by_noise=dict(zip(REGIMES,np.nanmean(e,axis=(0,2,3)).tolist())),
            by_position=dict(zip(POSITIONS,np.nanmean(e,axis=(0,1,3)).tolist())))
    return dict(inputs=inputs,results=results)


if __name__=="__main__":
    summary=dict(partition="development",first=100,last=124,binary=digest(BINARY))
    for key in ["block40","block28"]:
        summary[key]=summarize(Path(sys.argv[1]),key)
        print(key,{k:round(z["mse"],6) for k,z in summary[key]["results"].items()})
    (ROOT/"results/development.json").write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
