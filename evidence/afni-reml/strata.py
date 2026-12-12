"""Run STRATA.md. Keep all attempted fits in the denominator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import scipy
from calibration import ATTEMPTS, digest, student, wilson
from reference import correlation, dense_fit, encode

SEED = 20261212
PAIRS = [(0., 0.), (.45, .25), (.7, -.2), (.8, .6), (.4, 0.), (.95, 0.), (.4, 0.), (.4, 0.)]
C = np.array([[0., 0., 1.]])


def assess(effect, se, critical, failures=None):
    valid = np.isfinite(effect) & np.isfinite(se) & (se > 0)
    delivered = int(valid.sum())
    covered = int((abs(effect[valid]) <= critical*se[valid]).sum())
    lo, hi = wilson(covered, delivered) if delivered else (None, None)
    upper = wilson(ATTEMPTS-delivered, ATTEMPTS)[1]
    return dict(attempts=ATTEMPTS, delivered=delivered, failures=ATTEMPTS-delivered,
                reasons=failures or {}, covered=covered, wilson=[lo, hi], failure_upper=upper,
                coverage=covered/delivered if delivered else None,
                joint=covered/ATTEMPTS, null_rejection=1-covered/delivered if delivered else None,
                bias=effect[valid].mean() if delivered else None,
                empirical_sd=effect[valid].std(ddof=1) if delivered > 1 else None,
                mean_se=se[valid].mean() if delivered else None,
                passes=bool(delivered and lo >= .93 and hi <= .97 and upper <= .01))


def panel(rust, root, index, phase):
    root.mkdir(parents=True)
    n = 20 if index == 6 else 90
    lengths = [n, n]
    t = np.arange(2*n)
    if index == 7:
        rows = t[t % 5 < 2]
    elif index == 6:
        rows = t[t % 11 != 0]
    else:
        rows = t[(t % 11 != 0) & ~np.isin(t, [24, 25, 26, 91, 92])]
    x = np.column_stack([rows < n, rows >= n, np.sin(rows*.071)])
    critical = student.ppf(.975, len(rows)-3)

    def stream(k):
        return np.random.default_rng(np.random.SeedSequence([SEED, phase, index, k]))

    cov = correlation(*PAIRS[index], lengths, rows)
    y = (np.linalg.cholesky(cov) @ stream(0).standard_normal((len(rows), ATTEMPTS))).astype('<f4')
    known = dense_fit(x, y.astype(float), cov, [C], (0, 1))['tests'][0]
    result = dict(pair=PAIRS[index], phase=phase, panel=index, rows=len(rows),
                  known=assess(known['effect'][0], known['se'][0], critical))
    signals = root / 'targets.f32'
    y.tofile(signals)
    result['targets_sha256'] = digest(signals)
    if index < 6 and not result['known']['passes']:
        raise ValueError(f"known covariance failed: {result}")

    def run(mode, data=y, name=None):
        name = name or mode
        data.tofile(signals)
        case = dict(x=x, rows=rows, run_lengths=lengths, baseline=[0, 1], contrasts=[C],
                    mode=mode, grid=3, block_features=512, workers=1, cache_bytes=32*1024**2,
                    y_f32le=signals.name, features=data.shape[1], target_features=ATTEMPTS,
                    panels='panels.f32')
        spec = root / (name+'.json')
        spec.write_text(json.dumps(case, default=encode))
        start = time.monotonic()
        output = subprocess.run([str(rust), spec.name], cwd=root, check=True, stdout=subprocess.PIPE)
        elapsed = time.monotonic()-start
        fit = json.loads(output.stdout)
        voxels = fit['voxels']
        assert len(voxels) == ATTEMPTS
        def values(key):
            return np.array([v['tests'][0][key][0] if 'tests' in v else np.nan for v in voxels])
        reasons = Counter(v['status'] for v in voxels if 'tests' not in v)
        summary = assess(values('effect'), values('se'), critical, reasons)
        summary['process_seconds'] = elapsed
        pars = np.array([[v['a'], v['b']] for v in voxels if 'tests' in v])
        if len(pars):
            summary['mean_ar'] = pars[:, 0].mean()
        if mode in ('exact', 'expanded'):
            bound = .8 if mode == 'exact' else .96
            upper = pars[:, 0] >= bound-1e-10
            ma = abs(pars[:, 1]) >= bound-1e-10
            summary.update(ar_upper=upper.mean(), ar_zero=(pars[:, 0] == 0).mean(),
                           ma_boundary=ma.mean(), either_boundary=(upper | ma).mean(),
                           prepare_fit_seconds=fit['preparation_seconds']+fit['fit_seconds'],
                           cache_bytes=fit['cached_bytes'])
        result[name] = summary
        return voxels[0]

    run('exact')
    if phase:
        run('expanded')
        result['cost_ratio'] = result['expanded']['prepare_fit_seconds']/result['exact']['prepare_fit_seconds']
    else:
        for k, name in [(1, 'pooled'), (2, 'matched')]:
            rng = stream(k)
            factors = [np.linalg.cholesky(correlation(*pair, lengths, rows))
                       for pair in (PAIRS[:4] if k == 1 else [PAIRS[index]])]
            panels = root / 'panels.f32'
            with panels.open('wb') as f:
                for start in range(0, ATTEMPTS, 100):
                    batch = np.empty((min(100, ATTEMPTS-start), len(rows), 64), dtype='<f4')
                    for i, factor in enumerate(factors):
                        group = batch[:, :, i::len(factors)]
                        group[:] = factor @ rng.standard_normal(group.shape)
                    if start == 0:
                        first = batch[0].copy()
                    batch.tofile(f)
            sample = run('redraw', name=name)
            result[name]['representatives_sha256'] = digest(panels)
            panels.unlink()
            if k == 1:
                if 'tests' in sample:
                    fixed = run('shared_ar', np.column_stack([y, first]), 'conditional')
                    # Cross-check reuse of design-only preparation against the public API.
                    np.testing.assert_allclose([sample['a'], sample['tests'][0]['effect'][0], sample['tests'][0]['se'][0]],
                                               [fixed['a'], fixed['tests'][0]['effect'][0], fixed['tests'][0]['se'][0]],
                                               rtol=1e-10, atol=1e-12)
                else:
                    result['conditional'] = assess(np.full(ATTEMPTS, np.nan), np.zeros(ATTEMPTS),
                                                   critical, {sample['status']: ATTEMPTS})
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rust', required=True, type=Path)
    cli.add_argument('--phase', type=int, choices=[0, 1], default=0)
    cli.add_argument('--panels', type=int, nargs='+', default=list(range(8)))
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    for i in args.panels:
        dest = args.output.resolve() / f'{args.phase}-{i}'
        report = panel(args.rust.resolve(), dest, i, args.phase)
        report.update(seed=SEED, numpy=np.__version__, scipy=scipy.__version__,
                      rust_sha256=digest(args.rust), hashes={f: digest(Path(__file__).with_name(f))
                      for f in ['STRATA.md', 'strata.py', 'reference.py', 'calibration.py']})
        (dest / 'receipt.json').write_text(json.dumps(report, default=encode, indent=2, allow_nan=False)+'\n')
        print(i, {k: v['coverage'] for k, v in report.items() if isinstance(v, dict) and 'coverage' in v}, flush=True)
