"""Stage a non-overlapping second-protocol sample. Run fetch.py first."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np
from scipy.signal import welch

from fetch import BASE, ROOT, FROZEN, digest, retrieve

AFNI = {'3dvolreg': 'bb932c607346c16ab1a6f247bf4c7c4416f36dcf39b19c254307f6590e12d129',
        '3dAutomask': 'f66affeeb99ac19912ec991150106c12c2f324f73bf73db31ba3ffde447e6294'}
PINS = ROOT / 'results/staged.json'


def peak(channel, sample_rate, low, high):
    ok = np.isfinite(channel)
    if ok.mean() < .95 or len(channel) < 160 * sample_rate:
        return None
    t = np.arange(len(channel))
    signal = np.interp(t, t[ok], channel[ok])
    if np.std(signal) < 1.e-12:
        return None
    size = int(80 * sample_rate)
    freq, spectrum = welch(signal, fs=sample_rate, window='hann', nperseg=size,
                            noverlap=size//2, detrend='constant', average='median')
    band = (freq >= low) & (freq <= high)
    p = spectrum[band]
    if not np.isfinite(p).all() or p.max() <= 0 or p.max() < 3*np.median(p):
        return None
    return float(freq[band][np.argmax(p)])


def peaks(folder, record, run):
    name = record['subject']
    files = {}
    for label in ['meta', 'phys']:
        key = label+str(run)
        path = folder / (name+'-'+key)
        assert digest(path) == record['files'][key]['sha256']
        files[label] = path
    meta = json.loads(files['meta'].read_text())
    fs = meta['SamplingFrequency']
    with gzip.open(files['phys'], 'rt') as f:
        data = np.genfromtxt(f, delimiter='\t', missing_values='n/a', filling_values=np.nan)
    assert data.ndim == 2 and data.shape[1] == len(meta['Columns'])
    def get(key):
        return data[:, meta['Columns'].index(key)]
    return [peak(get('respiratory'), fs, .12, .45), peak(get('cardiac'), fs, .65, 1.8)]


def sha(array):
    return sha256(array.tobytes()).hexdigest()


def check_programs(afni):
    for name, expected in AFNI.items():
        if digest(afni/name) != expected:
            raise ValueError(f'AFNI binary mismatch for {name}')


def frame_mask(motion):
    # AFNI -1Dfile emits roll, pitch, yaw in degrees, then translations in mm.
    delta = np.abs(np.diff(motion, axis=0))
    fd = 50.*np.radians(delta[:, :3]).sum(axis=1) + delta[:, 3:].sum(axis=1)
    return (np.arange(len(motion)) >= 4) & np.isfinite(motion).all(axis=1) & (np.r_[np.inf, fd] <= .5)


def stage(job):
    i, item, folder, afni, expected = job
    name = item['subject']
    prior = folder / (name+'-record.json')
    dest = folder / (name+'.npz')
    if prior.exists() and dest.exists():
        record = json.loads(prior.read_text())
        assert record['script'] == digest(Path(__file__))
        with np.load(dest) as d:
            assert record['arrays'] == {k: sha(d[k]) for k in d.files}
        return record
    first = peaks(folder, item, 1)
    second = peaks(folder, item, 2)
    desc = folder/(name+'-bold')
    assert digest(desc) == item['files']['bold']['sha256']
    tr = json.loads(desc.read_text())['RepetitionTime']
    src = item['files']['image']
    with tempfile.TemporaryDirectory(dir=folder) as t:
        temp = Path(t)
        raw = temp/'orig.nii.gz'
        raw.write_bytes(retrieve(BASE+src['name'], expected['image'] if expected else None))
        assert raw.stat().st_size == src['size']
        image_hash = digest(raw)
        env = dict(os.environ, AFNI_DONT_LOGFILE='YES', AFNI_COMPRESSOR='NONE', OMP_NUM_THREADS='1')
        def execute(*cmd):
            p = subprocess.run([afni/cmd[0], *cmd[1:]], cwd=temp, capture_output=True, env=env)
            if p.returncode:
                raise RuntimeError(p.stderr.decode()[-700:])
        execute('3dvolreg','-base','4','-cubic','-1Dfile','motion.1D','-prefix','registered.nii','orig.nii.gz')
        execute('3dAutomask','-prefix','mask.nii','registered.nii')
        registered = nib.load(temp/'registered.nii')
        mask = nib.load(temp/'mask.nii')
        motion = np.loadtxt(temp/'motion.1D')
        np.testing.assert_allclose(mask.affine, registered.affine, atol=1.e-4)
        assert motion.shape == (registered.shape[3], 6)
        assert registered.shape[:3] == mask.shape and tr == 3.
        rows = np.flatnonzero(frame_mask(motion))
        points = np.argwhere(np.asarray(mask.dataobj) > 0)
        rng = np.random.default_rng([4620020, i])
        xyz = points[rng.choice(len(points), 256, replace=False)]
        y = np.asarray(registered.dataobj)[tuple(xyz.T)].T.copy()
        assert y.shape == (len(motion), 256)
        arrays = dict(y=y, xyz=xyz, motion=motion, rows=rows)
        record = dict(index=i, subject=name, n=len(y), retained=len(rows), tr=tr,
                      first=first, second=second, arrays={k: sha(v) for k, v in arrays.items()},
                      image=image_hash, script=digest(Path(__file__)))
        if expected is not None:
            assert record == expected
        np.savez(dest, **arrays)
        prior.write_text(json.dumps(record)+'\n')
        print(i,'staged',len(rows),'of',len(y),flush=True)
        return record


def main(folder, afni):
    check_programs(afni)
    assert digest(folder/'sample.json') == digest(FROZEN)
    manifest = json.loads(FROZEN.read_text())
    pins = json.loads(PINS.read_text())['records'] if PINS.exists() else [None]*32
    jobs = [(i, rec, folder, afni, pins[i]) for i, rec in enumerate(manifest['chosen'])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(stage, jobs))
    out = dict(source=digest(FROZEN), script=digest(Path(__file__)), providers=AFNI, records=records)
    if PINS.exists():
        assert out == json.loads(PINS.read_text())
    (folder/'staged.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
