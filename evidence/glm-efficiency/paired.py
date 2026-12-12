"""Paired resident REML comparison on a single staged benchmark case (macOS)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(exe, case):
    start = time.monotonic()
    proc = subprocess.run(['/usr/bin/time', '-l', str(exe.resolve()), 'case.json'],
                          cwd=case, check=True, capture_output=True)
    wall = time.monotonic() - start
    stats = json.loads(proc.stdout)
    rows = stats.pop('voxels')
    assert len(rows) == 50000
    stats.update(wall=wall, rss=int(re.search(rb'(\d+)\s+maximum resident set size',
                                               proc.stderr)[1]),
                 output_bytes=len(proc.stdout))
    # Read every reported value, including both general linear tests.
    assert all(set(v) == {'a', 'b', 'beta', 'variance', 'objective', 'full_f', 'tests'}
               and len(v['beta']) == 32 and len(v['tests']) == 2
               and all(set(t) == {'effect', 'se', 't', 'f', 'df'} for t in v['tests'])
               for v in rows)
    values = np.array([[v['a'], v['b'], *v['beta'], v['variance'], v['objective'],
                        v['full_f'], *(x for t in v['tests'] for x in
                                       [*t['effect'], *t['se'], *t['t'], t['f'], t['df']])]
                       for v in rows], dtype='<f8')
    assert values.shape == (50000, 50) and np.isfinite(values).all()
    stats['output_f64_sha256'] = hashlib.sha256(values.tobytes()).hexdigest()
    return stats, values


def compare(args):
    root = args.case
    case = json.loads((root / 'case.json').read_text())
    assert [case[k] for k in ['features', 'workers', 'grid', 'block_features', 'mode']] == [
        50000, 8, 3, 1024, 'adaptive']
    assert sum(case['run_lengths']) == 300 and len(case['rows']) == 288
    report = dict(case_sha256=digest(root / 'case.json'),
                  data_sha256=digest(root / case['y_f32le']),
                  before_sha256=digest(args.before), after_sha256=digest(args.after), pairs=[])
    for rep in range(args.pairs):
        pair, values = {}, {}
        after_first = args.after_first ^ (rep % 2 == 1)
        for key in (['after', 'before'] if after_first else ['before', 'after']):
            pair[key], values[key] = run(getattr(args, key), root)
        for field in ['df', 'full_df', 'evaluations', 'preparations', 'cached_factors']:
            assert pair['before'][field] == pair['after'][field], field
        # Exact per-band sizing changes retained capacity, not the search.
        assert pair['after']['cached_bytes'] <= pair['before']['cached_bytes'] <= case['cache_bytes']
        a, b = values['before'], values['after']
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        err = np.abs(b-a)
        pair.update(max_abs=float(err.max()), max_scaled=float((err/np.maximum(1, abs(a))).max()),
                    identical_grid_points=len(a))
        assert pair['max_scaled'] <= 2e-8
        report['pairs'].append(pair)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'before', 'after'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--pairs', type=int, default=3, help='Number of alternating pairs')
    cli.add_argument('--after-first', action='store_true', help='Start with the candidate')
    args = cli.parse_args()
    if args.pairs < 1:
        cli.error('--pairs must be positive')
    compare(args)
