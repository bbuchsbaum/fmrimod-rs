"""Compare fresh R results to the stored fixtures, including their source bindings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

GENERATORS = {'arp': 'arp_contract', 'rank_ar': 'rank_ar',
              'selected_gls': 'selected_gls', 'selected_estimation': 'selected_estimation',
              'selected_arp_estimation': 'selected_arp_estimation'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((check(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((check(x, y) for x, y in zip(a, b)), default=0.)
    if isinstance(a, (float, int)) and not isinstance(a, bool):
        err = abs(a-b) / max(1, abs(a))
        assert err <= 2e-8, (a, b)
        return err
    assert a == b
    return 0.


def verify(root):
    report = {}
    for name, generator in GENERATORS.items():
        package = 'fmri-noise' if name == 'arp' else 'fmri-reg'
        path = Path('crates') / package / 'tests/fixtures' / f'{name}.json'
        original = json.loads(path.read_text())
        fresh = json.loads((root / path).read_text())
        script = Path(f'scripts/generate_{generator}.R')
        entry = dict(fixture_sha256=digest(path), fresh_sha256=digest(root / path),
                     generator_sha256=digest(script), cases=len(original['cases']))
        if name == 'rank_ar':
            entry['provider'] = fresh['provider'].copy()
            assert fresh['provider']['archive_sha256'] == digest(root.parent / 'provider.tar')
            assert fresh['provider']['generator_sha256'] == digest(script)
            # R embeds build details. Only the installed binary may differ.
            for obj in (original, fresh):
                obj['provider'].pop('binary_sha256')
        if name == 'arp':
            assert path.read_bytes() == Path('crates/fmri-reg/tests/fixtures/arp.json').read_bytes()
            # Source checkout and installed library paths vary. Retain all
            # source hashes, the pinned provider commit and the R version.
            for obj in (original, fresh):
                obj['provenance'].pop('source')
                obj['provenance'].pop('binary_md5')
            entry['known'] = len(original['known'])
            entry['estimation_max_scaled'] = check(original['cases'], fresh['cases'])
        entry['max_scaled'] = check(original, fresh)
        report[name] = entry
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('oracle_root', type=Path)
    print(json.dumps(verify(cli.parse_args().oracle_root), indent=2))
