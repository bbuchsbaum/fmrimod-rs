"""Interface to the compiled estimator. Only the measured image and design cross."""
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent.parent
BINARY=REPO/"target/release/examples/ar_comparison"
RUST=("REML","REML-wide","voxel-AR6","local-AR1","local-AR6",
      "FAST-Rust","shared-shape","nonspatial","library","adaptive")


def packet(x,tr,mask,spacing,count,targets,lags,methods):
    n,p=x.shape
    spec=dict(n=n,p=p,voxels=int(mask.sum()),tr=tr,spacing=spacing.tolist(),
              maps=count,targets=targets,lags=lags,methods=methods)
    return (json.dumps(spec,separators=(",",":")),
            np.asarray(x,dtype="<f8").tobytes()+np.argwhere(mask).astype("<i4").tobytes())


def stream(x,tr,mask,spacing,maps,count,targets,lags,methods=RUST,binary=BINARY,folder=None):
    """The output ordering is the supplied order. Input indices are sorted
    to give the compiled program no access to the arrangement of test cells."""
    spec,header=packet(x,tr,mask,spacing,count,targets,lags,methods)
    reverse=[]
    with tempfile.TemporaryFile(dir=folder) as handle:
        handle.write(header)
        for ids,y in maps:
            assert len(ids)==len(np.unique(ids))==targets and y.shape==(len(x),int(mask.sum()))
            order=np.argsort(ids)
            reverse.append(np.argsort(order))
            handle.write(np.asarray(ids[order],dtype="<u8").tobytes())
            handle.write(np.asarray(y,dtype="<f4").tobytes())
        assert len(reverse)==count
        handle.seek(0)
        start=time.monotonic()
        call=subprocess.run([str(binary),spec],stdin=handle,capture_output=True)
        elapsed=time.monotonic()-start
    if call.returncode:
        raise RuntimeError(call.stderr.decode(errors="replace")[-1200:])
    info=[json.loads(line) for line in call.stderr.decode().splitlines()]
    assert len(info)==count+1 and [s["map"] for s in info[1:]]==list(range(count))
    raw=np.frombuffer(call.stdout,dtype="<f8").reshape(count,len(methods),targets,3+lags)
    ordered=np.take_along_axis(raw,np.array(reverse)[:,None,:,None],axis=2)
    for j,m in enumerate(methods):
        loss=~np.isfinite(raw[:,j]).all(axis=2)
        assert np.array_equal(loss.sum(axis=1),[s["methods"][m]["failures"] for s in info[1:]])
    return ordered,info,elapsed
