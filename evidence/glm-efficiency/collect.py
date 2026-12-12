"""Check numerical output before summarizing the paired microbenchmarks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

SHAPES = [(300, 8, 128), (300, 32, 128), (300, 32, 1024), (1200, 8, 128), (1200, 32, 256)]
BACKENDS = ['portable', 'accelerate']
REVISIONS = ['before', 'after']
PAIRS = range(1, 4)


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta = abs(a-b)
    err = float((delta/np.maximum(1, abs(a))).max())
    assert err <= 2e-8, err
    return dict(max_abs=float(delta.max()), max_scaled=err)


def grid(a):
    # Each fixed design writes ten fits (beta, variance and four t outputs),
    # two sets of three whitened X/Y pairs, two AR(4) rows and 11 moments.
    offset = sum(10*(p+5)*b + 2*(n+2*(n-n//25))*(p+b)+19 for n, p, b in SHAPES)
    np.testing.assert_array_equal(a[offset:offset+4], [90, 8297280]*2)
    blocks = a[offset+4:].reshape(2, 2 + 256*45)
    # Keep the evaluation and preparation counts and all AR and MA selections.
    return np.hstack((blocks[:, :2], blocks[:, 2:].reshape(2, 256, 45)[:, :, :2].reshape(2, -1)))


def micro(root):
    report = dict(comparisons={}, processes={}, measurements={})
    for rep in PAIRS:
        reference = np.fromfile(root / f'micro-portable-before-{rep}.bin', '<f8')
        selections = grid(reference)
        report['values_per_process'] = reference.size
        for backend in BACKENDS:
            data = {}
            for version in REVISIONS:
                prefix = f'micro-{backend}-{version}-{rep}'
                values = np.fromfile(root / f'{prefix}.bin', '<f8')
                np.testing.assert_array_equal(grid(values), selections)
                data[version] = values
                process = (root / f'{prefix}.time').read_text()
                report['processes'][prefix] = dict(
                    rss_bytes=int(re.search(r'(\d+)\s+maximum resident set size', process)[1]),
                    seconds=float(re.search(r'([\d.]+)\s+real', process)[1]),
                    sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                    vs_portable_baseline=compare(reference, values))
            report['comparisons'][f'{backend}-{rep}'] = compare(data['before'], data['after'])
    for backend in BACKENDS:
        measurements = {}
        for version in REVISIONS:
            for rep in PAIRS:
                rows = load_lines(root / f'micro-{backend}-{version}-{rep}.jsonl')
                assert len({r['key'] for r in rows}) == len(rows) == 124
                for r in rows:
                    entry = measurements.setdefault(r['key'], dict(iterations=r['iterations']))
                    assert entry['iterations'] == r['iterations'] and len(r['warm_ms']) == 5
                    entry.setdefault(version, []).append(
                        [r['calls'], r['requested_bytes'], r['first_ms'], *r['warm_ms']])
        for row in measurements.values():
            for version in REVISIONS:
                assert len(row[version]) == len(PAIRS)
                row[version+'_ms'] = median(median(s[3:]) for s in row[version])
        report['measurements'][backend] = measurements
    return report

def setup(root):
    # The separate instrumented run counts design SVD calls. Times come
    # from the ordinary binaries. Both use the same four setups in order.
    attempts = {}
    for version in REVISIONS:
        counts = defaultdict(list)
        for line in (root / f'{version}-counts.txt').read_text().splitlines():
            if line.startswith('prepare '):
                _, n, p, distinct, repeat = line.split()
                key = f'{n}/{p}/{distinct}'
                assert len(counts[key]) == int(repeat)
                counts[key].append(0)
            elif line.startswith('design-svd '):
                counts[key][-1] += 1
        assert len(counts) == 4
        for k, v in counts.items():
            expected = 2 if version == 'after' else (4 if k.endswith('true') else 3)
            assert v == [expected]*6
        attempts[version] = counts
    measurements = {}
    worst = 0
    for rep in PAIRS:
        pair = [load_lines(root / f'session-{ver}-{rep}.jsonl') for ver in REVISIONS]
        assert len(pair[0]) == len(pair[1]) == 24
        for a, b in zip(*pair):
            for k in ['n', 'p', 'repeat', 'distinct', 'pairs', 'rank', 'df', 'noise_rank']:
                assert a[k] == b[k]
            for k in ['phi', 'moments', 'condition', 'scale']:
                worst = max(worst, compare(np.asarray(a[k]), np.asarray(b[k]))['max_scaled'])
        for version, results in zip(REVISIONS, pair):
            for r in results:
                k = f"{r['n']}/{r['p']}/{str(r['distinct']).lower()}"
                assert k in attempts[version]
                entry = measurements.setdefault(k, {})
                summary = {field: r[field] for field in
                           ['required_numeric_bytes', 'peak_extra_live_bytes', 'retained_bytes',
                            'peak_above_retained_bytes', 'calls', 'rank', 'noise_rank', 'df',
                            'pairs', 'phi', 'condition', 'moments', 'scale']}
                obj = entry.setdefault(version, dict(values=summary, ms=[]))
                assert obj['values'] == summary
                if r['repeat'] == 0:
                    obj['ms'].append([])
                assert len(obj['ms'][-1]) == r['repeat']
                obj['ms'][-1].append(r['ms'])
    for entry in measurements.values():
        for version in REVISIONS:
            obj = entry[version]
            obj['median_ms'] = median(median(series[1:]) for series in obj['ms'])
    return dict(svd_calls=attempts, measurements=measurements, max_scaled=worst)


def projection(root):
    result = {}
    for version in REVISIONS:
        for rep in PAIRS:
            rows = load_lines(root / f'project-{version}-{rep}.jsonl')
            assert len(rows) == 16
            for r in rows:
                k = f"{r['backend']}/{r['n']}/{r['r']}/{r['features']}"
                assert r['max_error'] < 1e-11
                entry = result.setdefault(k, dict(iterations=r['iterations']))
                assert entry['iterations'] == r['iterations']
                obj = entry.setdefault(version, dict(max_error=r['max_error'], warm_us=[]))
                assert obj['max_error'] == r['max_error'] and len(r['warm_us']) == 5
                obj['warm_us'].append(r['warm_us'])
    for entry in result.values():
        for version in REVISIONS:
            obj = entry[version]
            assert len(obj['warm_us']) == len(PAIRS)
            obj['median_us'] = median(map(median, obj['warm_us']))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    d = cli.parse_args().directory
    for name, report in [('micro', micro(d)), ('session', setup(d)), ('projection', projection(d))]:
        with (d / f'{name}.json').open('w') as out:
            json.dump(report, out, allow_nan=False)
            out.write('\n')
