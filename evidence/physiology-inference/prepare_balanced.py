"""Prepare the experimental balanced interval for the two continuous frequency bands."""
import argparse
from pathlib import Path

import numpy as np

from folded_cal import CENTERS, Folded, train
from research import ROOT, SCOPE, digest, freeze, packed, read_design

SOURCES = ['prepare_balanced.py', 'folded_cal.py', 'minwidth.py', 'density.py',
           'FOLDED.md', 'BANDS.md', 'MATH.md']


def prepare(design, output, seed):
    if output.exists():
        raise FileExistsError(output)
    with np.load(design, allow_pickle=False) as data:
        if set(data.files) != {'x', 'c', 'lengths', 'rows', 'tr'}:
            raise ValueError('expected a design-only archive')
        g = read_design(data)
    if seed is None:
        seed = np.random.SeedSequence().entropy
    receipt = train(g, seed)
    receipt['preparation_sources'] = {p: digest(ROOT / p) for p in SOURCES}
    # Folded rejects a nonconverged fit. Never substitute the comparator.
    fit = Folded(g, receipt, 'balanced')
    record = freeze(fit, 'folded_balanced', CENTERS['breathing'], CENTERS['pulse'])
    with output.open('xb') as stream:
        stream.write(packed(record) + b'\n')
    print(SCOPE)
    print('Balanced rule with fixed bands, calibrated at', receipt['guard']['nodes'],
          'nodes. SHA-256', record['sha256'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('design', type=Path)
    cli.add_argument('bank', type=Path)
    cli.add_argument('--seed', type=int, help='Independent seed fixed before outcomes, random if omitted')
    args = cli.parse_args()
    prepare(args.design, args.bank, args.seed)
