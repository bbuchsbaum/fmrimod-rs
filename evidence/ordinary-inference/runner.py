"""Interface to the independent compiled path. Always retain failed features."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent.parent
DEFAULT=REPO/'target/release/examples/ordinary'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(x,c,spec,z,y,**settings):
    assert x.shape[0]==len(spec['rows'])==z.shape[0]==y.shape[0]
    assert x.shape[1]==len(c)
    values=dict(spec,p=len(c),draws=z.shape[1],count=y.shape[1],**settings)
    return json.dumps(values,separators=(',',':')),b''.join(np.asarray(a,dtype='<f8').tobytes()
                                                            for a in [x,c,z,y.T])


def run(x,c,spec,z,y,binary=DEFAULT,**settings):
    args,data=payload(x,c,spec,z,y,**settings)
    call=subprocess.run([str(binary),args],input=data,capture_output=True)
    if call.returncode:
        raise RuntimeError(call.stderr.decode()[-600:])
    result=np.frombuffer(call.stdout,dtype='<f8').reshape(y.shape[1],8)
    receipt=json.loads(call.stderr)
    receipt.update(input_sha256=sha(data),settings_sha256=sha(args.encode()),
                   output_sha256=sha(call.stdout),binary_sha256=sha(binary.read_bytes()))
    return result,receipt
