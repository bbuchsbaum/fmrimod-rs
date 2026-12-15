"""Resolve the held-out public sample in hash order using file availability only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import xml.etree.ElementTree as ET

BASE = 'https://s3.amazonaws.com/openneuro.org/'
DATA = 'ds003592/'
ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'results/sample.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def retrieve(url, expected=None):
    for i in range(4):
        try:
            with urlopen(url, timeout=180) as f:
                content = f.read()
                if f.headers.get('Content-Length'):
                    assert len(content) == int(f.headers['Content-Length'])
            break
        except (HTTPError, URLError, TimeoutError, ConnectionError):
            if i == 3:
                raise
            time.sleep(2**i)
    if expected is not None and sha256(content).hexdigest() != expected:
        raise ValueError(f'Public data changed at {url}')
    return content


def listing(prefix):
    url = BASE + '?list-type=2&delimiter=/&prefix=' + DATA + prefix
    doc = ET.fromstring(retrieve(url))
    if doc.findtext('{*}IsTruncated') != 'false':
        raise ValueError('truncated listing')
    names = [e.text.split('/')[-2] for e in doc.findall('{*}CommonPrefixes/{*}Prefix')]
    files = {x.findtext('{*}Key'): int(x.findtext('{*}Size')) for x in doc.findall('{*}Contents')}
    return names, files


def sources(s):
    files = {}
    missing = []
    for run in [1, 2]:
        folder = f'{s}/ses-{run}/func/'
        prefix = DATA + folder + f'{s}_ses-{run}_task-rest_'
        _, available = listing(folder)
        pairs = [('phys' + str(run), 'physio.tsv.gz'),
                 ('meta' + str(run), 'physio.json')]
        if run == 2:
            pairs += [('image', 'echo-2_bold.nii.gz'), ('bold', 'echo-2_bold.json')]
        for key, label in pairs:
            name = prefix + label
            if name not in available:
                missing.append(key)
            else:
                files[key] = dict(name=name, size=available[name])
    return dict(subject=s, missing=missing, files=files)


def sample():
    names = [s for s in listing('')[0] if s.startswith('sub-')]
    names.sort(key=lambda x: sha256(('range20261212'+x).encode()).digest())
    assert len(names) == 301
    skipped, chosen = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(names), 8):
            for record in pool.map(sources, names[i:i+8]):
                if record['missing']:
                    skipped.append(dict(subject=record['subject'], missing=record['missing']))
                else:
                    chosen.append(record)
                if len(chosen) == 32:
                    return dict(study=DATA, count=len(names), skipped=skipped, chosen=chosen)
    raise ValueError('insufficient public recordings')


def download(item, key, folder):
    source = item['files'][key]
    path = folder / (item['subject'] + '-' + key)
    if not path.exists() or digest(path) != source.get('sha256'):
        data = retrieve(BASE + source['name'], source.get('sha256'))
        assert len(data) == source['size']
        path.write_bytes(data)
    source['sha256'] = digest(path)
    return path


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(FROZEN.read_text()) if FROZEN.exists() else sample()
    print('Available', len(manifest['chosen']), 'missing', len(manifest['skipped']), flush=True)
    # Only peripheral traces and sidecars. Second-run images are reserved.
    def get(item):
        for key in sorted(item['files']):
            if key != 'image':
                download(item, key, dest)
        return json.loads((dest/(item['subject']+'-bold')).read_text())['RepetitionTime']
    with ThreadPoolExecutor(max_workers=4) as pool:
        tr = list(pool.map(get, manifest['chosen']))
    manifest['script'] = digest(Path(__file__))
    manifest['tr'] = tr
    out = dest / 'sample.json'
    out.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    if FROZEN.exists():
        assert digest(out) == digest(FROZEN)
    print('Repetition times', sorted(set(tr)))
