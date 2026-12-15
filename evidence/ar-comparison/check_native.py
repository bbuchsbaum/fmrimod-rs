"""Check provider calls against independent calculations on verification maps."""
from pathlib import Path
import json
import os
import sys
import tempfile

import nibabel as nib
import numpy as np
from scipy.linalg import toeplitz

from native import Spm, verify, fit, verify_fit, NATIVE, ROOT, digest
from simulation import draw, TASKS, oracle, laws

sys.path.insert(0,str(ROOT.parent/"afni-reml"))
from reference import correlation


def full_gls(x,y,c):
    w=np.linalg.cholesky(c)
    z=np.linalg.solve(w,x)
    v=np.linalg.solve(w,y)
    b=np.linalg.lstsq(z,v,rcond=None)[0]
    res=v-z@b
    stderr=np.linalg.norm(np.linalg.pinv(z)[-1])*np.linalg.norm(res)/np.sqrt(len(x)-x.shape[1])
    return b[-1],stderr


def compare_one(spm,name):
    m=draw(name,"verification",0)
    x,y=m.x,m.y[:,m.ids].astype(float)
    n=len(x)
    xyz=np.argwhere(m.mask)[m.ids]
    audit=dict(input=m.fingerprint(), n=n,p=x.shape[1],targets=len(xyz))
    with tempfile.TemporaryDirectory(dir=os.environ["ARROOT"]) as directory:
        folder=Path(directory)
        lags=n-1 if name=="slow" else 24
        r=fit(folder,x,m.tr,m.mask,m.spacing,m.y,m.ids,NATIVE,spm,audit=audit,lags=lags)
        image=np.asarray(nib.load(folder/"input.nii").dataobj)
        np.testing.assert_array_equal(image[tuple(xyz.T)].T,y)
        ab=nib.load(folder/"var.nii").get_fdata()[tuple(xyz.T)].reshape(len(xyz),-1)[:,:2]
        mat=np.loadtxt(folder/"design.xmat.1D")
        labels=next(l for l in (folder/"design.xmat.1D").read_text().splitlines()
                    if "ColumnLabels" in l).split('"')[1].split(";")
        index=[s.strip() for s in labels].index("target#0")
        mat=mat[:,[j for j in range(x.shape[1]) if j!=index]+[index]]
        afni=[]
        known=[]
        ref=oracle(name,m)
        for j,(a,b) in enumerate(ab):
            C=correlation(float(a),float(b),[n],np.arange(n),.0001)
            u,s=full_gls(mat,y[:,j],C)
            afni.append(abs(u/s-r["AFNI"][j,0]/r["AFNI"][j,1]))
            u,s=full_gls(x,y[:,j],toeplitz(laws(name)[m.truth[j]]))
            known.append(abs(u/s-ref[j,0]/ref[j,1]))
        audit["afni_max_t"]=max(afni)
        audit["known_max_t"]=max(known)
        audit["film_max_t"]=verify_fit(x,y,r["FILM"],"FILM",len(m.ids))
        for mode in ("AR","FAST"):
            short=r["SPM-"+mode]
            full=spm.fit(folder,n,m.mask,xyz,mode,True,audit,lags)
            t1=short[:,0]/short[:,1]
            t2=full[:,0]/full[:,1]
            audit[mode+"_max_t"]=float(np.max(abs(t1-t2)))
            audit[mode+"_max_acf"]=float(np.max(abs(short[:,3:]-full[:,3:])))
            assert np.min(short[:,2])>n-x.shape[1]-.1
        print(name,json.dumps(audit),flush=True)
        assert max(known)<1.e-8 and max(afni)<2.e-4
        assert audit["film_max_t"]<5.e-4
        for mode in ("AR","FAST"):
            assert audit[mode+"_max_t"]<1.e-4 and audit[mode+"_max_acf"]<1.e-6
            assert 0<audit[mode+"-full"]["selected"]==audit[mode+"-memory"]["selected"]
    return audit


def main():
    receipt=dict(providers=verify(),source={k:digest(ROOT/k) for k in
                                  ("native.py","spm_provider.m","simulation.py","check_native.py")})
    with Spm() as spm:
        receipt["checks"]={name:compare_one(spm,name) for name in TASKS}
    Path(sys.argv[1]).write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
