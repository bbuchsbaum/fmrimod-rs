"""Attribute I/O using separate, instrumented example binaries in a scratch archive."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

READER = """
use fmri_data::{ArrayReader, ReadCost, ReadSelection, DType, NumericBlock};

struct Timed<R> {
    inner: R,
    elapsed: f64,
    bytes: usize,
    max_peak: usize,
    calls: usize,
}

impl<R: ArrayReader> ArrayReader for Timed<R> {
    fn shape(&self) -> [usize; 2] { self.inner.shape() }
    fn dtype(&self) -> DType { self.inner.dtype() }
    fn estimate(&self, selection: &ReadSelection) -> fmri_data::Result<ReadCost> {
        self.inner.estimate(selection)
    }
    fn read(&mut self, selection: &ReadSelection, budget: MemoryBudget)
        -> fmri_data::Result<NumericBlock> {
        let cost = self.estimate(selection)?;
        self.bytes += cost.output_bytes;
        self.max_peak = self.max_peak.max(cost.peak_bytes);
        self.calls += 1;
        let start = Instant::now();
        let block = self.inner.read(selection, budget);
        self.elapsed += start.elapsed().as_secs_f64();
        block
    }
}
"""


def replace(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def build(root):
    src = root / 'after/src'
    examples = src / 'crates/fmri-reg/examples'
    resident = (examples / 'afni_reml.rs').read_text()
    resident = replace(resident, 'let bytes = fs::read(path)?;', '''
        let start = Instant::now();
        let bytes = fs::read(path)?;
        let read = start.elapsed().as_secs_f64();
        eprintln!("{}", json!({"read_seconds":read, "source_bytes":bytes.len()}));
        let decode = Instant::now();''')
    resident = replace(resident, 'let values = bytes', 'let values: Vec<f64> = bytes')
    resident = replace(resident, '        Array2::from_shape_vec(', '''
        eprintln!("{}", json!({"decode_seconds":decode.elapsed().as_secs_f64(),
                               "resident_f64_bytes":values.len()*8}));
        Array2::from_shape_vec(''')
    resident = replace(resident, 'let mut output = BufWriter', '''
    let sink = Instant::now();
    let mut output = BufWriter''')
    resident = replace(resident, 'output.flush()?;', '''
    output.flush()?;
    eprintln!("{}", json!({"sink_seconds":sink.elapsed().as_secs_f64()}));''')
    stream = (examples / 'stream_reml.rs').read_text() + READER
    stream = replace(stream, 'let mut reader = ctx.open(&source);', '''
    let mut reader = Timed { inner: ctx.open(&source), elapsed:0., bytes:0, max_peak:0, calls:0 };''')
    stream = replace(stream, 'out.flush()?;', '''
    let flush = Instant::now();
    out.flush()?;
    sink_seconds += flush.elapsed().as_secs_f64();
    eprintln!("{}", json!({"read_seconds":reader.elapsed, "read_calls":reader.calls,
        "source_bytes":reader.bytes, "max_reader_peak_bytes":reader.max_peak}));''')
    for name, code in [('resident', resident), ('stream', stream)]:
        with (examples / f'io_{name}.rs').open('x') as out:
            out.write(code)
    subprocess.run(['cargo', 'build', '--release', '--locked', '--all-features',
                    '-p', 'fmri-reg', '--example', 'io_resident', '--example', 'io_stream'],
                   env=dict(os.environ, CARGO_TARGET_DIR=str(root / 'after/target')),
                   cwd=src, check=True)


def measure(root):
    case = root / 'after-afni'
    results = []
    for rep in range(3):
        samples, records = {}, {}
        for mode in (['resident', 'stream'] if rep % 2 == 0 else ['stream', 'resident']):
            exe = root / 'after/target/release/examples' / f'io_{mode}'
            resident = mode == 'resident'
            start = time.monotonic()
            proc = subprocess.run([exe, 'case.json'] if resident else [exe],
                                  cwd=case, check=True, capture_output=True)
            sample = dict(wall=time.monotonic()-start, stdout_bytes=len(proc.stdout),
                          binary_sha256=sha256(exe.read_bytes()).hexdigest())
            for line in proc.stderr.splitlines():
                sample.update(json.loads(line))
            if resident:
                stats = json.loads(proc.stdout)
                records[mode] = stats.pop('voxels')
                sample.update(stats)
                assert sample['source_bytes'] == 57600000
                assert sample['resident_f64_bytes'] == 115200000
            else:
                records[mode] = [json.loads(line) for line in proc.stdout.splitlines()]
                assert sample['source_bytes'] == 120000000 and sample['read_calls'] == 49
            samples[mode] = sample
        assert len(records['stream']) == 50000 and records['stream'] == records['resident']
        results.append(samples)
        del records
    print(json.dumps(dict(pairs=results, identical_records_per_pair=50000), indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=['build', 'measure'])
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    (build if args.mode == 'build' else measure)(args.root.resolve())
