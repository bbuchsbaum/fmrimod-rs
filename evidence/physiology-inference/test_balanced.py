"""Check the balanced design-only command through both consumers of a saved bank."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from audit_folded import cover, verify_binding
from audit_tools import reproduce, result
from checks import fixture
from folded_cal import Folded
from prepare_balanced import prepare, SOURCES
from research import ROOT, digest
from test_runner import inputs, fail


def check(folder):
    g = fixture()
    inp = inputs(g)
    design, bank = folder / 'design.npz', folder / 'bank.json'
    np.savez(design, **inp)
    observations, output = folder / 'data.npz', folder / 'intervals.npz'
    y = np.random.default_rng(4610099).normal(size=(g.n, 97))
    y[:, -1] = np.nan
    y[:, -2] = g.x[:, 0]
    np.savez(observations, **inp, y=y)
    missed = fail(lambda: prepare(observations, bank, 4610098))
    assert not bank.exists()

    def run(name, *args):
        subprocess.run([sys.executable, ROOT / name, *args], check=True, cwd=folder)

    run('prepare_balanced.py', design, bank, '--seed', '4610098')
    missed += fail(lambda: prepare(design, bank, 4610098))
    record = json.loads(bank.read_text())
    body = record['body']
    assert body['family'] == 'folded_balanced' and body['seed'] == 4610098
    rec = body['receipt']
    assert rec['preparation_sources'] == {f: digest(ROOT / f) for f in SOURCES}
    cover(g, rec)
    pair = verify_binding(g, rec, 1)
    live = Folded(g, rec, 'balanced').apply(y)
    run('research.py', 'apply', bank, observations, output, '--batch', '13')
    worst = 0.
    with np.load(output, allow_pickle=False) as out:
        assert str(out['family']) == body['family'] and str(out['bank_hash']) == record['sha256']
        np.testing.assert_array_equal(out['delivered'], np.arange(97) < 95)
        for name in ['estimate', 'lower', 'upper', 'diagnostic_se']:
            first, other = getattr(live, name), out[name]
            assert np.isnan(other[-2:]).all()
            worst = max(worst, float(np.max(abs(first[:-2] - other[:-2]))))
            np.testing.assert_allclose(first, other, rtol=1.e-10, atol=1.e-10, equal_nan=True)

    cases, report = folder / 'cases.json', folder / 'report.json'
    cases.write_text(json.dumps({'line': [[.35, 0, 0], [.35, 5, 0], [.30, 18, 1.041]]}))
    run('check_design.py', design, bank, cases, report, '--seed', '4610100')
    study = json.loads(report.read_text())
    assert study['bank_sha256'] == record['sha256'] and study['family'] == body['family']
    case = study['results']['line']
    assert case['seed'] == [4610100, 4620090, 0]
    reproduce(g, g.cov(case['truth']), case)
    for m in case['methods'].values():
        result(m, case['methods']['known'])
    return dict(sources={p: digest(ROOT / p) for p in [*SOURCES, 'test_balanced.py', 'audit_folded.py',
                     'test_runner.py', 'check_design.py', 'research.py', 'audit.py', 'audit_tools.py']},
                versions=body['versions'], rejected=missed, delivered=int(live.delivered.sum()),
                unavailable=int((~live.delivered).sum()), max_error=worst, binding_check=pair,
                smoke_input=case['input_sha256'], smoke_draws=study['draws_per_case'],
                smoke_decision=case['methods']['candidate']['passes'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable numerical assertions')
    with tempfile.TemporaryDirectory() as scratch:
        answer = check(Path(scratch))
    with Path(sys.argv[1]).open('x') as dest:
        dest.write(json.dumps(answer, indent=2, allow_nan=False) + '\n')
