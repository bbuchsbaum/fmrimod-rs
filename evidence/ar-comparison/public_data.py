"""Select independent public pairs by availability. Stage one axial slab at a time.

Run from the repository root with pinned AFNI programs in PATH. Only public
run paths, hashes, geometry and counts travel. No images enter the checkout.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = "https://s3.amazonaws.com/openneuro.org/"
AFNI = {"3dvolreg": "bb932c607346c16ab1a6f247bf4c7c4416f36dcf39b19c254307f6590e12d129",
        "3dAutomask": "f66affeeb99ac19912ec991150106c12c2f324f73bf73db31ba3ffde447e6294"}
N = 192
STUDIES = {"ds003673": (1, 10), "ds003592": (3, 4)}
CURL = ["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "--max-time", "600"]


def digest(path):
    h = sha256()
    with open(path, "rb") as stream:
        while data := stream.read(1 << 20):
            h.update(data)
    return h.hexdigest()


def listing(prefix):
    data = subprocess.check_output(CURL + [BASE + "?list-type=2&delimiter=/&prefix=" + prefix])
    doc = ET.fromstring(data)
    if doc.findtext("{*}IsTruncated") != "false":
        raise ValueError("truncated S3 listing")
    folders = [x.text.split("/")[-2] for x in doc.findall("{*}CommonPrefixes/{*}Prefix")]
    files = {x.findtext("{*}Key"): int(x.findtext("{*}Size")) for x in doc.findall("{*}Contents")}
    return folders, files


def paths(study, subject):
    start = study + "/" + subject + "/"
    if study == "ds003673":
        return [start + f"func/{subject}_task-rest_run-0{r}_bold" for r in [1, 2]]
    return [start + f"ses-{r}/func/{subject}_ses-{r}_task-rest_echo-2_bold" for r in [1, 2]]


def resolve(study, subject):
    stems = paths(study, subject)
    files = {}
    for prefix in sorted(set(s.rsplit("/", 1)[0] + "/" for s in stems)):
        files.update(listing(prefix)[1])
    if not all(s + ext in files for s in stems for ext in [".nii.gz", ".json"]):
        return None
    return dict(study=study, subject=subject, stems=stems,
                sizes=[files[s+".nii.gz"] for s in stems])


def select():
    prior = json.loads((ROOT.parent/"physiology-inference/results/sample.json").read_text())
    used = {a["subject"] for a in prior["chosen"] + prior["skipped"]}
    choices, skipped = [], []
    for study in STUDIES:
        names = [s for s in listing(study+"/")[0] if s.startswith("sub-") and
                 (study != "ds003592" or s not in used)]
        names.sort(key=lambda s: sha256(("ar-map-pairs-20261212"+study+s).encode()).digest())
        with ThreadPoolExecutor(max_workers=4) as pool:
            pairs = list(pool.map(lambda s: resolve(study, s), names[:32]))
        chosen = [p for p in pairs if p][:27]
        skipped += [(study,s) for s,p in zip(names,pairs) if p is None]
        if len(chosen) < min(27, len(names)):
            raise ValueError("not enough pairs in leading 32")
        choices += chosen
    return dict(chosen=choices, missing=skipped)


def run(cwd, *cmd):
    env = dict(os.environ, AFNI_DONT_LOGFILE="YES", AFNI_COMPRESSOR="NONE",
               AFNI_VERSION_CHECK="NO", OMP_NUM_THREADS="1")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1300:])


def stage(pair, folder):
    key = pair["study"]+"-"+pair["subject"]
    receipt, archive = folder/(key+".json"), folder/(key+".npz")
    if receipt.exists() and archive.exists():
        row = json.loads(receipt.read_text())
        assert row["source"] == pair
        with np.load(archive) as a:
            assert row["arrays"] == {k: sha256(a[k].tobytes()).hexdigest() for k in a}
        return row
    tr, skip = STUDIES[pair["study"]]
    inputs, arrays = [], {}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        for k, stem in enumerate(pair["stems"]):
            if shutil.disk_usage(temp).free < 8*(1 << 30):
                raise RuntimeError("low disk space")
            for ext in [".json", ".nii.gz"]:
                path = temp/("orig"+ext)
                subprocess.run(CURL+[BASE+stem+ext, "-o", path], check=True)
                inputs.append(digest(path))
            assert path.stat().st_size == pair["sizes"][k]
            assert json.loads((temp/"orig.json").read_text())["RepetitionTime"] == tr
            img = nib.load(path)
            assert img.shape[3] >= skip+N and abs(img.header.get_zooms()[3]-tr)<1.e-4
            if k == 1:
                assert img.shape[:3] == spatial
                np.testing.assert_allclose(img.header.get_zooms()[:3], spacing, atol=1.e-4)
            else:
                spatial = img.shape[:3]
                spacing = np.array(img.header.get_zooms()[:3], dtype=float)
            base = "train.nii[0]" if k else "0"
            dest = "test.nii" if k else "train.nii"
            run(temp,"3dvolreg","-base",base,"-cubic","-float","-1Dfile",f"m{k}.1D",
                "-prefix",dest,f"orig.nii.gz[{skip}..{skip+N-1}]")
            registered = nib.load(temp/dest)
            assert registered.shape == (*spatial,N)
            motion = np.loadtxt(temp/f"m{k}.1D")
            assert motion.shape == (N,6) and np.isfinite(motion).all()
            if not k:
                run(temp,"3dAutomask","-prefix","mask.nii",dest)
                mask = np.asarray(nib.load(temp/"mask.nii").dataobj) > 0
                mid = int(np.median(np.nonzero(mask)[2]))
                slab = slice(mid-4,mid+5)
                mask = mask[:,:,slab]
                arrays.update(mask=mask,spacing=spacing)
            block = np.asarray(registered.dataobj[:,:,slab,:], dtype="<f4")
            # All masked locations are retained. Subsequent prediction failures
            # are counted. No test data are used to select the slab or mask.
            y = block[mask].T.copy()
            assert y.shape==(N,int(mask.sum())) and np.isfinite(y).all()
            arrays["y"+str(k)] = y
            arrays["motion"+str(k)] = motion
        np.savez(archive, **arrays)
        row = dict(source=pair, inputs=inputs, n=N, tr=tr, skip=skip, middle=mid,
                   shape=list(mask.shape), voxels=int(mask.sum()), spacing=spacing.tolist(),
                   arrays={k:sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})
        receipt.write_text(json.dumps(row, sort_keys=True)+"\n")
        print(key,"staged",int(mask.sum()),flush=True)
        return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--select",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError("enable Python checks")
    folder=a.folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    sample=ROOT/"public-pairs.json"
    if a.select:
        choices=select()
        (folder/sample.name).write_text(json.dumps(choices,indent=2)+"\n")
        print(len(choices["chosen"]), "eligible pairs")
        return
    for exe, pin in AFNI.items():
        if digest(shutil.which(exe))!=pin:
            raise RuntimeError("wrong provider: "+exe)
    pairs=json.loads(sample.read_text())["chosen"]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(lambda item: stage(item,folder),pairs[:a.limit]))
    result=dict(pairs=digest(sample),script=digest(Path(__file__)),programs=AFNI,records=rows)
    (folder/"staged.json").write_text(json.dumps(result,indent=2)+"\n")
    pins=ROOT/"results/staged.json"
    if not a.limit and pins.exists():
        assert result==json.loads(pins.read_text())


if __name__=="__main__":
    main()
