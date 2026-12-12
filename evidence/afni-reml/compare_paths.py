"""Compare reader/sink and resident output, plus retained-fit edits (macOS)."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from afni_baseline import digest


def compare(args):
    root = args.case.resolve()
    case = json.loads((root / 'case.json').read_text())
    start = time.monotonic()
    stage = root / 'original.f64'
    raw = np.asanyarray(nib.load(root / 'input.nii').dataobj)
    data = raw.reshape((case['features'], -1), order='F')
    selected = np.fromfile(root / case['y_f32le'], '<f4').reshape(-1, case['features'])
    np.testing.assert_array_equal(data.T[case['rows']], selected)
    with stage.open('xb') as out:
        data.astype('<f8').tofile(out)
    staging = time.monotonic()-start
    del raw, selected, data
    report = dict(stage_seconds=staging, stage_bytes=stage.stat().st_size,
                  stage_sha256=digest(stage), input_sha256=digest(root/'input.nii'),
                  case_sha256=digest(root/'case.json'), pairs=[], edits=[],
                  binaries={k: digest(getattr(args, k)) for k in ('resident','stream','before','after')})

    def run(key):
        cmd = ['/usr/bin/time', '-l', str(getattr(args, key).resolve())]
        if key == 'resident':
            cmd.append('case.json')
        start = time.monotonic()
        proc = subprocess.run(cmd, cwd=root, check=True, capture_output=True)
        wall = time.monotonic()-start
        log = proc.stderr.decode()
        rss = int(re.search(r'(\d+)\s+maximum resident set size', log)[1])
        if key == 'resident':
            stats = json.loads(proc.stdout)
            rows = stats.pop('voxels')
        else:
            stats = json.loads(log.splitlines()[0])
            rows = [json.loads(line) for line in proc.stdout.splitlines()]
        return rows, dict(wall=wall, rss=rss, **stats)

    for rep in range(3):
        pair = {}
        results = {}
        for key in (['resident', 'stream'] if rep % 2 == 0 else ['stream', 'resident']):
            results[key], pair[key] = run(key)
        assert len(results['stream']) == case['features']
        assert results['stream'] == results['resident'], 'order or numerical mismatch'
        report['pairs'].append(pair)
        del results
    report['identical_voxels_per_pair'] = case['features']
    for rep in range(5):
        pair = {}
        for key in (['before', 'after'] if rep % 2 == 0 else ['after', 'before']):
            raw = subprocess.check_output([str(getattr(args, key).resolve())], text=True)
            samples = np.loadtxt(raw.splitlines())[1:]  # first round warms the retained fit
            pair[key] = samples.tolist()
        np.testing.assert_allclose(np.array(pair['before'])[:, 2:], np.array(pair['after'])[:, 2:],
                                   rtol=1e-10, atol=1e-10)
        report['edits'].append(pair)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'resident', 'stream', 'before', 'after'):
        cli.add_argument(key, type=Path)
    compare(cli.parse_args())
