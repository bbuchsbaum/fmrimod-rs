"""Post-primary robustness check on new targets, panels and integration banks."""
import argparse
from pathlib import Path

import study

# Freeze after the first study. No tuning, no combining passes.
if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rust',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('seed',type=int,choices=(12122027,12122028,12122029))
    args = cli.parse_args()
    study.SEED = args.seed
    study.PAIRS.extend([(.87,-.13),(.94,.10)])
    dest = args.out/str(args.seed)
    dest.mkdir(parents=True,exist_ok=True)
    for i in (3,5,9,11,12):
        study.run(i,args.rust.resolve(),dest)
