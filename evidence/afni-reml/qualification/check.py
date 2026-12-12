"""Verify receipt denominators, Wilson bounds, input hashes and dense Grid 3 fits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import binomtest

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from reference import correlation, dense_fit, encode


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(r):
    assert r['known']['passes']
    for key, h in r['hashes'].items():
        assert digest(root.parent/key) == h
    for method in ('known', 'exact', 'expanded') if r['phase'] else ('known', 'exact', 'matched', 'pooled', 'conditional'):
        m = r[method]
        n, delivered, covered = m['attempts'], m['delivered'], m['covered']
        assert n == 5000 and n-delivered == m['failures'] == sum(m['reasons'].values())
        upper = binomtest(n-delivered, n).proportion_ci(method='wilson').high
        assert abs(upper-m['failure_upper']) < 1e-12 and m['joint'] == covered/n
        if delivered:
            interval = binomtest(covered, delivered).proportion_ci(method='wilson')
            np.testing.assert_allclose(interval, m['wilson'], rtol=0, atol=1e-12)
            assert m['coverage'] == covered/delivered
            assert m['passes'] == (interval.low >= .93 and interval.high <= .97 and upper <= .01)
        else:
            assert not m['passes'] and m['coverage'] is None and covered == 0


def dense_check(rust, r, work):
    # Regenerate, verify the entire target array, then use its first 16 features.
    n = 20 if r['panel'] == 6 else 90
    t = np.arange(2*n)
    rows = t[t % 5 < 2] if r['panel'] == 7 else t[t % 11 != 0]
    if r['panel'] < 6:
        rows = np.setdiff1d(rows, [24, 25, 26, 91, 92])
    x = np.column_stack([rows < n, rows >= n, np.sin(rows*.071)])
    c = [np.array([[0., 0., 1.]])]
    rng = np.random.default_rng([r['seed'], r['phase'], r['panel'], 0])
    y = np.linalg.cholesky(correlation(*r['pair'], [n,n], rows)) @ rng.normal(size=(len(rows), 5000))
    assert sha256(y.astype('<f4').tobytes()).hexdigest() == r['targets_sha256']
    y = y[:, :16].astype('<f4').astype(float)
    errors = {}
    for mode, bound in [('exact', .8)] + ([('expanded', .96)] if r['phase'] else []):
        case = dict(mode=mode, x=x, y=y, contrasts=c, baseline=[0,1], run_lengths=[n,n],
                    rows=rows, grid=3, workers=1, cache_bytes=32*1024**2)
        spec = work/'check.json'
        spec.write_text(json.dumps(case, default=encode))
        results = json.loads(subprocess.check_output([rust, spec]))['voxels']
        assert len(results) == y.shape[1]
        scores = {}
        for j in range(-8, 9):
            for i in range(9):
                if i+j > 0 or (i,j) == (0,0):
                    cov = correlation(i*bound/8, j*bound/8, [n,n], rows)
                    scores[i,j] = dense_fit(x, y, cov, c, (0,1))['score']
        maxima = np.zeros(4)
        for k, v in enumerate(results):
            coarse = [(i,j) for i,j in scores if i%2 == j%2 == 0]
            best = min(coarse, key=lambda key: scores[key][k])
            local = [p for p in scores if max(abs(p[a]-best[a]) for a in [0,1]) <= 2]
            i,j = min(local, key=lambda key: scores[key][k])
            np.testing.assert_allclose([v['a'], v['b']], [i*bound/8, j*bound/8], rtol=0, atol=1e-12)
            cov = correlation(v['a'], v['b'], [n,n], rows)
            ref = dense_fit(x, y[:, k:k+1], cov, c, (0,1))
            test = ref['tests'][0]
            actual = [v['objective'], v['variance'], v['tests'][0]['effect'][0], v['tests'][0]['se'][0]]
            expected = [ref['score'][0], ref['variance'][0], test['effect'][0,0], test['se'][0,0]]
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
            maxima = np.maximum(maxima, np.abs(np.subtract(actual, expected)))
        errors[mode] = dict(zip(['score','variance','effect','se'], maxima))
    return errors


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rust', type=Path)
    args = cli.parse_args()
    details = {}
    with tempfile.TemporaryDirectory() as tmp:
        for phase, panels in [(0,range(8)),(1,[2,3,5,6])]:
            for panel in panels:
                key = f'{phase}-{panel}'
                report = json.loads((root/(key+'.json')).read_text())
                assert (report['phase'],report['panel']) == (phase,panel)
                verify(report)
                details[key] = dense_check(args.rust.resolve(), report, Path(tmp))
    print(json.dumps(dict(source_sha256=digest(Path(__file__)), rust_sha256=digest(args.rust),
                          first_targets=16, max_abs_errors=details), indent=2))
