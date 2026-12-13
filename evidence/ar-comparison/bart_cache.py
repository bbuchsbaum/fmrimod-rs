"""Fetch the public BART subset without touching pre-existing datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

from public_data import BASE, CURL, ROOT, digest


def receive(job):
    cache, name, size, algorithm, expected = job
    target = cache / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.resolve().is_relative_to(cache) or target.is_symlink():
        raise ValueError(f"unexpected destination {target}")

    def check(path):
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"wrong size for {name}")
        with path.open("rb") as f:
            if file_digest(f, algorithm).hexdigest() != expected:
                raise ValueError(f"checksum mismatch for {name}")

    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            partial = Path(work) / "download"
            subprocess.run(CURL + [BASE + name, "-o", partial], check=True)
            check(partial)
            if target.exists():
                raise FileExistsError(target)
            partial.rename(target)
    check(target)
    return name, digest(target), target.stat().st_size


def record(path, value):
    if path.exists():
        if path.read_text() != value:
            raise FileExistsError(path)
    else:
        with path.open("x") as f:
            f.write(value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cache = a.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "AR-STUDY.txt"
    if not marker.exists() and any(cache.iterdir()):
        raise ValueError("use a dedicated empty folder")
    record(marker, "Public OpenNeuro ds000001 functional subset for fmrimod-rs.\n"
           "Source " + BASE + "ds000001/\n"
           "Three BART runs and events per participant, no anatomy.\n"
           "See ds000001/README for source attribution and SHA256SUMS for file checks.\n")
    selection = json.loads((ROOT / "bart-pairs.json").read_text())
    jobs = [(cache, name, None, "sha256", sha) for name, sha in selection["metadata"].items()]
    for entry in selection["chosen"]:
        for s in entry["runs"]:
            jobs.extend([(cache, s["stem"] + "_events.tsv", None, "sha256", s["events"]),
                         (cache, s["stem"] + "_bold.nii.gz", s["bytes"], "md5", s["md5"])])
    assert len(set(j[1] for j in jobs)) == len(jobs)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        hashes, total = [], 0
        for name, checksum, size in pool.map(receive, jobs):
            hashes.append(f"{checksum}  {name}\n")
            total += size
            if name.endswith(".nii.gz"):
                print("verified", len(hashes), "of", len(jobs), name, flush=True)
    record(cache / "SHA256SUMS", "".join(sorted(hashes)))
    print(len(hashes), "public files verified,", total, "bytes")


if __name__ == "__main__":
    main()
