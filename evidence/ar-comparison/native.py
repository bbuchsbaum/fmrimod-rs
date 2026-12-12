"""Run actual AFNI, FSL FILM and SPM programs on the same float32 image.

Each result has one row per requested location in caller order and columns for
effect, provider standard error, denominator df, then correlations at lags 1..L.
"""
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
L = 24  # Synthetic scores. A caller may request the entire correlation sequence.
NATIVE = ("AFNI", "FILM", "SPM-AR", "SPM-FAST")
PINS = {"3dREMLfit": "19ad5c08f1159b008f26629fe1905124e42b1d06158b740856ce2b7004b68cb2",
        "3dDeconvolve": "15b893363e53cf51f7b862f2edef6f43b2d9de3560a1a166e95cfdce1043f52f",
        "3dinfo": "51ff2689fe8b5253a2c33fc183e38eb6762ae9fccd1bac8770093f565d4391a4",
        "film_gls": "5e2eccca716b410ee4f7a4c1d3632dfcb02d2ec298ff6ee6c6e7f3b0daa56b80"}
SPM_FILES = ("spm_Ce.m", "spm_reml.m", "spm_est_non_sphericity.m", "spm_spm.m",
             "spm_sp.m", "spm_inv.m", "spm_sqrtm.m", "spm_contrasts.m",
             "spm_SpUtil.m", "spm_dx.m", "spm_defaults.m", "spm_Q.m")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def exe(program):
    if program == "film_gls":
        return Path(os.environ["FSLDIR"])/"bin"/program
    return Path(shutil.which(program))


def verify():
    if not __debug__:
        raise RuntimeError("enable assertions")
    for flag in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        assert os.environ[flag] == "1"
    assert os.environ["FSLOUTPUTTYPE"] == "NIFTI"
    assert {k:digest(exe(k)) for k in PINS} == PINS
    spm = Path(os.environ["SPM_DIR"])
    sources = {k:digest(spm/k) for k in SPM_FILES}
    fsl = Path(os.environ["FSLDIR"])/"src/fsl-film"
    code = {k:digest(fsl/k) for k in ("film_gls.cc","GlimGls.cc","AutoCorrEstimator.cc","AutoCorrEstimator.h")}
    return dict(executables=PINS, spm=sources, film=code)


def run(cwd, exe_name, *args):
    p = subprocess.run([exe(exe_name),*args], cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(exe_name+" "+(p.stdout+p.stderr)[-1200:])
    return p.stdout.strip()


def rows(a,b,df,rho):
    size=len(a)
    return np.column_stack((a,b,np.full(size,df),np.broadcast_to(rho,(size,rho.shape[-1]))))


def afni_acf(a,b,lags):
    ab=a+b
    lam=ab*(1+a*b)/(ab**2+1-a**2)
    value=lam[:,None]*a[:,None]**np.arange(lags)
    width=np.ones(len(a))
    keep=(a!=0)&(np.abs(lam)>=1.e-4)
    width[keep]+=np.ceil(np.log(.0001/np.abs(lam[keep]))/np.log(np.abs(a[keep])))
    return np.where((np.abs(lam[:,None])<.0001)|(np.arange(1,lags+1)>width[:,None]),0.,value)


def vest(path, a, contrast=False):
    with path.open("w") as f:
        f.write(f"/NumWaves\t{a.shape[1]}\n")
        f.write(("/NumContrasts" if contrast else "/NumPoints")+f"\t{len(a)}\n/Matrix\n")
        np.savetxt(f,a,fmt="%.17g")


def image(folder,x,tr,mask,spacing,y):
    assert x.ndim==2 and mask.ndim==3 and mask.dtype==bool
    assert y.shape==(len(x),int(mask.sum())) and y.dtype==np.float32
    assert np.isfinite(y).all() and y.min()>0 and y.std(axis=0).min() > 1.e-4
    assert np.all(x[:,0]==1.) and np.max(abs(x[:,1:].mean(axis=0)))<1e-9
    assert np.linalg.matrix_rank(x)==x.shape[1]
    flat=np.zeros((*mask.shape,len(x)),dtype="<f4",order="F")
    flat[mask,:]=y.T
    affine=np.diag([*spacing,1.])
    affine[0,0]*=-1
    nii=nib.Nifti1Image(flat,affine)
    nii.header.set_zooms((*spacing,float(tr)))
    nii.header.set_xyzt_units("mm","sec")
    nib.save(nii,folder/"input.nii")
    assert nib.load(folder/"input.nii").dataobj.offset==352
    nib.save(nib.Nifti1Image(mask.astype("u1"),affine),folder/"include.nii")
    np.savetxt(folder/"x.txt",x,fmt="%.17g")
    np.savetxt(folder/"spm-in.txt",[[*mask.shape,tr]],fmt="%.17g")


def afni(folder,x,xyz,audit,lags):
    n,p=x.shape
    np.savetxt(folder/"target.1D",x[:,[-1]],fmt="%.17g")
    nuisance=[]
    if p>2:
        np.savetxt(folder/"nuisance.1D",x[:,1:-1],fmt="%.17g")
        nuisance=["-ortvec","nuisance.1D","nuis"]
    run(folder,"3dDeconvolve","-input","input.nii","-mask","include.nii","-polort","0",
        *nuisance,"-num_stimts","1","-stim_file","1","target.1D","-stim_label","1","target",
        "-x1D","design.xmat.1D","-x1D_stop")
    mat=np.loadtxt(folder/"design.xmat.1D")
    labels=next(l for l in (folder/"design.xmat.1D").read_text().splitlines()
                if "ColumnLabels" in l).split('"')[1].split(";")
    last=[s.strip() for s in labels].index("target#0")
    mat=mat[:,[j for j in range(p) if j!=last]+[last]]
    err=np.max(abs(mat-x))
    assert err<1e-5,err
    assert np.max(abs(np.linalg.pinv(mat)[-1]-np.linalg.pinv(x)[-1]))<1e-6
    run(folder,"3dREMLfit","-input","input.nii","-mask","include.nii","-matrix","design.xmat.1D",
        "-Grid","3","-noFDR","-tout","-Rbuck","afni.nii","-Rvar","var.nii")
    def read(name):
        a=nib.load(folder/name).get_fdata()
        return a[tuple(xyz.T)].reshape((len(xyz),-1))
    labels=run(folder,"3dinfo","-label","afni.nii").split("|")
    header=run(folder,"3dinfo","-verb","afni.nii")
    assert re.search(r"statcode = fitt;\s+statpar = "+str(n-p)+r"\b",header)
    values=read("afni.nii")
    beta=values[:,labels.index("target#0_Coef")]
    t=values[:,labels.index("target#0_Tstat")]
    ab=read("var.nii")[:,:2]
    with np.errstate(divide="ignore",invalid="ignore"):
        se=beta/t
    if audit is not None:
        audit.update(afni_design_error=float(err),afni_labels=labels)
    return rows(beta,se,n-p,afni_acf(*ab.T,lags))


def film(folder,x,xyz,audit,lags):
    n,p=x.shape
    vest(folder/"design.mat",x[:,1:])
    vest(folder/"design.con",np.eye(p-1)[[-1]],True)
    run(folder,"film_gls","--in=input.nii","--rn=film","--pd=design.mat","--thr=0",
        "--sa","--ms=5","--con=design.con")
    out=folder/"film"
    df=float(np.loadtxt(out/"dof"))
    assert df==n-p
    def read(name):
        return nib.load(out/(name+".nii")).get_fdata()[tuple(xyz.T)]
    beta=read("cope1")
    se=np.sqrt(read("varcope1"))
    t=read("tstat1")
    assert beta.shape==se.shape==t.shape==(len(xyz),)
    good=np.isfinite(se)&(se>0)
    np.testing.assert_allclose(t[good],beta[good]/se[good],atol=1.e-5,rtol=2.e-6)
    ac=read("threshac1")
    assert ac.ndim==2 and 1<ac.shape[1]<=lags+1
    with np.errstate(divide="ignore",invalid="ignore"):
        ac=ac/ac[:,[0]]
    if audit is not None:
        audit.update(film_lags=ac.shape[1]-1,film_df=df)
    return rows(beta,se,df,np.pad(ac[:,1:],((0,0),(0,lags+1-ac.shape[1]))))

class Spm:
    """Long-lived Octave process. No pooling across maps."""
    def __enter__(self):
        self.proc=subprocess.Popen(["octave-cli","-qf",str(ROOT/"spm_provider.m")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.receive("READY")
        return self

    def receive(self,start):
        for line in self.proc.stdout:
            if line.startswith(start):
                return line.strip()
            if line.startswith("ERROR"):
                raise RuntimeError(line.rstrip())
        raise RuntimeError("SPM terminated unexpectedly")

    def __exit__(self,*_):
        self.proc.stdin.close()
        code=self.proc.wait(timeout=90)
        self.proc.stdout.close()
        if code:
            raise RuntimeError(f"failed Octave process {code}")

    def fit(self,folder,n,mask,xyz,mode,full,audit,lags=L):
        print(str(folder),mode,int(full),sep="\t",end="\n ",file=self.proc.stdin,flush=True)
        count=int(self.receive("DONE").split()[1])
        raw=np.fromfile(folder/f"{mode}-{int(full)}.bin",dtype="<f8")
        df,ac=raw[0],raw[1:n+1]
        assert len(raw)==1+n+3*mask.size and 0<df<n
        ids=np.ravel_multi_index(xyz.T,mask.shape,order="F")
        beta,se,t=raw[n+1:].reshape(3,-1)[:,ids]
        good=np.isfinite(se)&(se>0)
        np.testing.assert_allclose(t[good],beta[good]/se[good],atol=5.e-6,rtol=2.e-6)
        if audit is not None:
            audit[mode+("-full" if full else "-memory")]=dict(df=df,selected=count)
        return rows(beta,se,df,ac[1:lags+1]/ac[0])


def fit(folder,x,tr,mask,spacing,y,ids,methods,spm=None,full=False,audit=None,lags=L):
    xyz=np.argwhere(mask)[ids]
    image(folder,x,tr,mask,spacing,y)
    result={}
    for method in methods:
        start=time.perf_counter()
        if method=="AFNI":
            values=afni(folder,x,xyz,audit,lags)
        elif method=="FILM":
            values=film(folder,x,xyz,audit,lags)
        elif method.startswith("SPM-"):
            values=spm.fit(folder,len(x),mask,xyz,method[4:],full,audit,lags)
        else:
            raise ValueError(method)
        result[method]=values
        if audit is not None:
            audit[method+"_s"]=time.perf_counter()-start
    return result


def verify_fit(x,y,out,provider,checks=10):
    """Independent GLS or Fourier-domain reconstruction at selected sites."""
    n,p=x.shape
    diff=[]
    for j in np.linspace(0,len(out)-1,min(checks,len(out))).astype(int):
        beta,se,df=out[j,:3]
        ac=np.r_[1.,out[j,3:]]
        if provider=="FILM":
            # FILM's zero-padded filter suppresses DC, unlike a Cholesky GLS.
            # Input was demeaned in float32. A constant is absorbed in the df
            # but sigma^2 uses trace of residual projection for remaining EVs.
            m=1 << (n-1).bit_length()
            kernel=np.zeros(m)
            ac=ac[:min(n//2,len(ac))]
            kernel[:len(ac)]=ac
            kernel[-(len(ac)-1):]=ac[1:][::-1]
            h=np.abs(np.fft.rfft(kernel))
            h[1:]=1./np.sqrt(h[1:]); h[0]=0.
            sample=np.column_stack((x[:,1:],y[:,j].astype(float)))
            sample-=sample.mean(axis=0)
            w=np.fft.irfft(np.fft.rfft(sample,n=m,axis=0)*h[:,None],n=m,axis=0)[:n]
            design,v=w[:,:-1],w[:,-1]
            denom=n-p+1
        else:
            raise ValueError("need the complete ACF for this provider")
        b=np.linalg.lstsq(design,v,rcond=None)[0]
        resid=v-design@b
        unit=np.linalg.norm(np.linalg.pinv(design)[-1])
        delta=abs(beta/se-b[-1]/(unit*np.sqrt(resid@resid/denom)))
        diff.append(float(delta))
    return max(diff)
