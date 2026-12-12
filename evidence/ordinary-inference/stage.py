"""Sample public, preprocessed runs without retaining full images on disk."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parent
UCLA = 'https://s3.amazonaws.com/openneuro/ds000030/ds000030_R1.0.5/uncompressed/'
LIST = ('https://s3.amazonaws.com/openneuro?list-type=2&delimiter=/&prefix='
        'ds000030/ds000030_R1.0.5/uncompressed/derivatives/fmriprep/')
BART = json.loads((ROOT.parent/'real-multirun/source-files.json').read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def public_ids():
    with urlopen(LIST,timeout=60) as f:
        doc = ET.fromstring(f.read())
    if doc.findtext('{*}IsTruncated') != 'false':
        raise ValueError('incomplete public listing')
    ids = [t.text.split('/')[-2] for t in doc.findall('{*}CommonPrefixes/{*}Prefix')
           if '/sub-' in t.text]
    return sorted(ids,key=lambda x:hashlib.sha256(('ordinary1212'+x).encode()).digest())[:24]


def download(url,work,manifest,pins):
    file = work/url.split('/')[-1]
    for attempt in range(4):
        try:
            with urlopen(url,timeout=120) as f,file.open('wb') as out:
                shutil.copyfileobj(f,out,1024*1024)
                if f.headers.get('Content-Length') and int(f.headers['Content-Length'])!=out.tell():
                    raise OSError('incomplete download')
            break
        except (URLError,OSError) as e:
            if getattr(e,'code',None) in (403,404) or attempt==3:
                raise
            time.sleep(2**attempt)
    value = digest(file)
    if pins is not None and pins.get(url)!=value:
        raise ValueError('unpinned source or checksum mismatch')
    if file.name in BART:
        assert BART[file.name]['sha256']==value
    manifest[url]=value
    return file


def inputs(subject,run):
    if run==0:
        prefix = f'{subject}_task-rest_bold'
        root = f'{UCLA}derivatives/fmriprep/{subject}/func/{prefix}'
        space = root+'_space-MNI152NLin2009cAsym'
        return dict(mask=space+'_brainmask.nii.gz', bold=space+'_preproc.nii.gz',
                    confounds=root+'_confounds.tsv', meta=f'{UCLA}{subject}/func/{prefix}.json')
    prefix = f'{subject}_task-balloonanalogrisktask_run-{run}'
    space = prefix+'_space-MNI152NLin2009cAsym_res-2'
    files = dict(mask=space+'_desc-brain_mask.nii.gz',bold=space+'_desc-preproc_bold.nii.gz',
                 confounds=prefix+'_desc-confounds_timeseries.tsv',
                 events=f'{subject}_task-balloonanalogrisktask_run-{run:02d}_events.tsv',
                 meta='task-balloonanalogrisktask_bold.json')
    return {k:BART[v]['url'] for k,v in files.items()}


def patches(mask,seed):
    # Uniform masked centers with at least twelve available neighbors.
    eligible = mask & (convolve(mask.astype(np.int32),np.ones((3,3,3),int),mode='constant')>=13)
    coords = np.argwhere(eligible)
    rng = np.random.default_rng([3512020,seed])
    centers = coords[rng.choice(len(coords),256,replace=False)]
    offsets = np.array(list(itertools.product((-1,0,1),repeat=3)))
    sample = []
    for c in centers:
        pool = c+offsets
        pool = pool[((pool>=0)&(pool<mask.shape)).all(axis=1)]
        pool = pool[mask[tuple(pool.T)]]
        order = np.argsort(((pool-c)**2).sum(axis=1)+rng.random(len(pool))*.1)
        sample.append(pool[order[:13]])
    indices = np.array(sample)
    assert np.array_equal(indices[:,0],centers)
    return indices


def extract(subject,seed,runs,out,pins):
    manifest = {}
    info = dict(subject=subject,seed=seed,runs=[],sources=manifest)
    arrays = {}
    def get(url):
        return download(url,work,manifest,pins)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        masks = [nib.load(get(inputs(subject,r)['mask'])) for r in runs]
        affine = masks[0].affine
        for mask in masks:
            np.testing.assert_array_equal(mask.affine,affine)
        support = np.logical_and.reduce([np.asarray(m.dataobj)>0 for m in masks])
        loc = patches(support,seed)
        arrays['locations']=loc
        arrays['affine']=affine
        for r in runs:
            src=inputs(subject,r)
            tr = json.loads(get(src['meta']).read_text())['RepetitionTime']
            with get(src['confounds']).open() as f:
                conf=list(csv.DictReader(f,delimiter='\t'))
            motion = ['X','Y','Z','RotX','RotY','RotZ'] if not r else [
                'trans_x','trans_y','trans_z','rot_x','rot_y','rot_z']
            fd = 'framewise_displacement' if r else 'FramewiseDisplacement'
            arrays[f'motion{r}']=np.array([[float(row[k]) for k in motion] for row in conf])
            arrays[f'fd{r}']=np.array([float(row[fd]) if row[fd]!='n/a' else np.nan for row in conf])
            if not r:
                arrays['compcor']=np.array([[float(row[f'aCompCor{i:02}']) for i in range(5)] for row in conf])
            else:
                arrays[f'events{r}']=np.array(get(src['events']).read_text())
            if shutil.disk_usage(out).free<1_700_000_000:
                raise OSError('insufficient free space for one compressed image')
            path=get(src['bold'])
            img=nib.load(path)
            assert img.shape[:3]==support.shape and img.shape[3]==len(conf)
            np.testing.assert_array_equal(img.affine,affine)
            assert img.header.get_zooms()[3]==tr
            data=np.asarray(img.dataobj)[tuple(loc.transpose(2,0,1))]
            assert np.isfinite(data).all() and data.shape==(256,13,len(conf))
            arrays[f'y{r}']=np.asarray(data,dtype='<f4')
            info['runs'].append(dict(run=r,scans=len(conf),tr=tr))
            path.unlink()
    info['staged_sha256']={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()}
    np.savez(out/(subject+'.npz'),**arrays)
    return info


if __name__=='__main__':
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    source = ROOT/'results/sources.json'
    pinned = json.loads(source.read_text()) if source.exists() else None
    ids = pinned['rest'] if pinned else public_ids()
    assert len(set(ids))==24
    tasks = ids+['sub-01','sub-02','sub-03']
    completed = {}
    for i,s in enumerate(tasks):
        meta=out/(s+'.json')
        expected=pinned['records'][s] if pinned else None
        if meta.exists() and (out/(s+'.npz')).exists():
            entry=json.loads(meta.read_text())
        else:
            try:
                entry=extract(s,i,[0] if i<24 else [1,2],out,
                              expected['sources'] if expected else None)
            except HTTPError as error:
                if error.code!=404 or i>=24:
                    raise
                entry=dict(subject=s,missing=error.url,code=404,sources={})
            meta.write_text(json.dumps(entry,indent=2)+'\n')
        if expected is not None and expected!=entry:
            raise ValueError(f'staging differs for public sample {i}')
        completed[s]=entry
        print(i,'missing' if 'missing' in entry else 'staged',flush=True)
    (out/'sources.json').write_text(json.dumps(dict(rest=ids,records=completed,
              nibabel=nib.__version__,numpy=np.__version__,script=digest(Path(__file__))),indent=2)+'\n')
