"""Validate the recorded comparisons and their bindings from a clean checkout."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIMIT = 2e-8


def read(name):
    return json.loads((HERE / name).read_text())


def receipt(name):
    return read(f'receipts/{name}.json')


def main():
    if not __debug__:
        raise SystemExit('Run without -O to enable the qualification checks')
    ledger = read('ledger.json')
    controls = ledger['controls']
    assert len(controls) == len({r['issue'] for r in controls}) == 8
    for row in controls:
        assert row['status'] == 'PASS' and row['revision'] == ledger['candidate']
        assert row['entry_points'] and row['command'] and row['receipts']
        for receipt_name in row['receipts']:
            assert 'evidence/glm-efficiency/' + receipt_name in ledger['sha256']
    for name, expected in ledger['sha256'].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name

    previous = read('initial/ledger.json')
    assert previous['candidate'] == ledger['initial_pass']['source']
    assert previous['baseline'] == ledger['baseline']
    prefix = 'evidence/glm-efficiency/'
    for old, expected in previous['sha256'].items():
        if old.startswith(prefix + 'receipts/') or old == prefix + 'checks.json':
            path = HERE / 'initial' / old[len(prefix):]
            assert sha256(path.read_bytes()).hexdigest() == expected, path
    checks = read('checks.json')
    assert checks['revision'] == ledger['candidate']
    assert len(checks['commands']) == 19
    assert any(r['baseline'] == '068f037' and r['observed'] == 0. and r['expected'] == 1.
               for r in checks['red_regressions'])
    assert all(r['exit_code'] == 0 and not r.get('failed') for r in checks['commands'])
    extra = checks['compatibility']
    assert extra['base'] == ledger['baseline'] and extra['exit_code'] == 0
    assert extra['passed'] == 115 and extra['failed'] == 0
    hosted = checks['hosted']
    assert hosted['commit'] == ledger['candidate'] and hosted['conclusion'] == 'success'
    assert len(hosted['jobs']) == 3 and all(job['conclusion'] == 'success' for job in hosted['jobs'])
    assert checks['reconstruction']['cases'] == 490
    assert checks['reconstruction']['fallbacks'] == 155
    assert all(row['worst_error'] <= LIMIT and row['self_fits'] == 490
               for row in checks['screen'].values())
    assert set(checks['screen']) == {'Portable', 'Accelerate'}
    assert checks['cache']['candidate_attempts'] == [90, 90]
    assert checks['cache']['baseline_attempts'] == [90, 1585]
    consumer = receipt('consumer')
    assert consumer['revision'] == ledger['candidate'] and consumer['failure'] is None
    assert len(consumer['commands']) == 8 and all(r['exit_code'] == 0 for r in consumer['commands'])
    references = receipt('r-fixtures')
    assert len(references) == 5 and all(r['max_scaled'] <= LIMIT for r in references.values())
    assert references['rank_ar']['provider']['archive_sha256'] == ledger['fmriAR_archive']
    assert references['rank_ar']['provider']['commit'] == ledger['fmriAR_commit']
    assert references['arp']['estimation_max_scaled'] == 0 and references['arp']['cases'] == 16
    for name, row in references.items():
        generator = 'arp_contract' if name == 'arp' else name
        assert row['generator_sha256'] == ledger['sha256'][f'scripts/generate_{generator}.R']
        assert row['fixture_sha256'] == ledger['sha256'][f'crates/fmri-reg/tests/fixtures/{name}.json']
    assert all(r['identity_error'] < LIMIT for r in receipt('cosine').values())
    stress = receipt('algebra')
    assert len(stress['sha256_both_revisions']) == 5
    for key, r in stress['native'].items():
        error = r['fields'].index('baseline_relative_variance_error')
        assert len(r['rows']) == 90
        assert sum(x[error] > LIMIT for x in r['rows']) == r['current_failures']
        assert r['current_failures'] == {'accelerate': 67, 'portable': 65}[key]
        assert stress['inplace'][key]['separate_max_error'] == 0

    micro = receipt('micro')
    assert micro['values_per_process'] == 5917479
    assert len(micro['comparisons']) == 6 and len(micro['processes']) == 12
    assert all(r['max_scaled'] <= LIMIT for r in micro['comparisons'].values())
    assert all(r['vs_portable_baseline']['max_scaled'] <= LIMIT for r in micro['processes'].values())
    for backend in ['portable', 'accelerate']:
        data = micro['measurements'][backend]
        assert len(data) == 124
        for row in data.values():
            for side in ['before', 'after']:
                assert len(row[side]) == 3 and all(len(s) == 8 for s in row[side])
                assert row[side+'_ms'] == median(median(s[3:]) for s in row[side])
    session = receipt('session')
    assert session['max_scaled'] <= LIMIT
    assert len(session['measurements']) == len(session['svd_calls']['after']) == 4
    prior_setups = read('initial/receipts/session.json')['measurements']
    for key, setup in session['measurements'].items():
        # Each qualified setup has at least 64 rows and exactly 64 representatives.
        prior = prior_setups[key]['after']['values']['required_numeric_bytes']
        assert setup['after']['values']['required_numeric_bytes'] == prior + 64 * 64 * 8
        n = 4 if key.endswith('true') else 3
        assert session['svd_calls']['before'][key] == [n] * 6
        assert session['svd_calls']['after'][key] == [2] * 6
        for field in ('rank', 'df', 'noise_rank', 'pairs'):
            assert setup['before']['values'][field] == setup['after']['values'][field]
        for r in setup.values():
            assert len(r['ms']) == 3 and all(len(samples) == 6 for samples in r['ms'])
            assert r['median_ms'] == median(median(v[1:]) for v in r['ms'])
    for projected in receipt('projection').values():
        for side in ['before', 'after']:
            row = projected[side]
            assert row['max_error'] < 1e-11
            assert row['median_us'] == median(map(median, row['warm_us']))

    afni = {s: receipt(s+'-afni') for s in ('before', 'after')}
    pairs = receipt('paired')
    assert afni['before']['source_hashes'] == afni['after']['source_hashes']
    assert pairs['case_sha256'] == afni['after']['source_hashes']['case.json']
    assert pairs['data_sha256'] == afni['after']['source_hashes']['selected.f32le']
    for side, report in afni.items():
        assert report['workers'] == 8 and report['block'] == 1024 and len(report['samples']) == 3
        assert report['shape'] == [300, 32, 50000] and report['retained'] == 288
        assert report['rust_sha256'] == pairs[side + '_sha256'] == ledger['binaries'][side]['afni_reml']
        assert report['afni_sha256'] == receipt('smoke')['executables']['3dREMLfit']['sha256']
    assert len(pairs['pairs']) == 3
    repeats = receipt('repeats')
    assert len(repeats['pairs']) == 9
    for key in ('case_sha256', 'data_sha256', 'before_sha256', 'after_sha256'):
        assert repeats[key] == pairs[key]
    # Each JSON object preserves the invocation order from paired.py.
    for i, pair in enumerate(pairs['pairs'] + repeats['pairs']):
        assert list(pair)[:2] == (['after', 'before'] if i % 2 else ['before', 'after'])
        for side in ('before', 'after'):
            sample = pair[side]
            assert sample['output_f64_sha256'] == pairs['pairs'][0][side]['output_f64_sha256']
            assert 0 < sample['fit_seconds'] < sample['wall'] and sample['rss'] > 0
        assert pair['identical_grid_points'] == 50000 and pair['max_scaled'] <= LIMIT
        for key in ('cached_factors', 'df', 'full_df', 'preparations', 'evaluations'):
            assert pair['before'][key] == pair['after'][key]
        assert pair['after']['cached_bytes'] <= pair['before']['cached_bytes'] <= afni['after']['cache_bytes']
    binary = afni['after']['rust_sha256']
    assert receipt('dense')['rust_sha256'] == receipt('bart')['rust_sha256'] == binary
    assert receipt('smoke')['rust']['sha256'] == binary
    assert receipt('multirun')['max_abs_effect_difference_between_gap_policies'] > 1e-5
    assert receipt('bart')['staged_manifest_sha256'] == ledger['public_BART_staged_manifest']
    assert receipt('bart')['upstream_receipt_sha256'] == ledger['sha256']['evidence/real-multirun/receipt.json']
    assert receipt('smoke')['reference_sha256'] == ledger['sha256']['evidence/afni-reml/reference.py']
    assert receipt('bart')['voxels'] == receipt('multirun')['features'] == 7780
    for result in receipt('multirun')['results'].values():
        assert result['max_abs_errors']['effect'] <= 9.1e-12
        assert result['max_abs_errors']['variance'] <= 1.1e-11
    dense = receipt('dense')
    assert dense['first_targets'] == 16 and len(dense['max_abs_errors']) == 12
    models = [v for panel in dense['max_abs_errors'].values() for v in panel.values()]
    assert len(models) == 16 and max(v['score'] for v in models) <= 1.09e-12
    assert all(max(v.values()) < 1e-9 for v in models)
    paths, io = receipt('paths'), receipt('io')
    assert paths['binaries']['resident'] == binary and paths['case_sha256'] == pairs['case_sha256']
    assert paths['binaries']['stream'] == ledger['binaries']['after']['stream_reml']
    assert len(paths['pairs']) == len(io['pairs']) == 3
    assert len(paths['edits']) == 5
    for side in ('before', 'after'):
        assert paths['binaries'][side] == ledger['binaries'][side]['repeat_contrasts']
        for edit in paths['edits']:
            assert len(edit[side]) == 5
            for (_, _, t, f) in edit[side]:
                expected_t, expected_f = receipt('peer')['nilearn_edit_sums']
                assert abs(t - expected_t) <= 1e-10 * (1 + abs(expected_t))
                assert abs(f - expected_f) <= 1e-10 * (1 + abs(expected_f))
    assert paths['identical_voxels_per_pair'] == io['identical_records_per_pair'] == 50000
    for pair in io['pairs']:
        assert pair['resident']['source_bytes'] == 57600000
        assert pair['stream']['source_bytes'] == 120000000 and pair['stream']['read_calls'] == 49
    print('PASS: source and receipt hashes, numerical bounds, paired workloads and medians')


if __name__ == '__main__':
    main()
