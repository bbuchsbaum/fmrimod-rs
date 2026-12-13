use fmri_data::*;
use std::{io::Write, time::Instant};
#[test]
fn gaps() {
    let [n, p] = [240, 1024];
    let mut f = tempfile::NamedTempFile::new().unwrap();
    let bytes: Vec<_> = (0..n * p).flat_map(|i| (i as f64).to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
    let src = SourceSpec::feature_major_f64_file(f.path(), [n, p]).unwrap();
    let ctx = ExecutionContext::new(MemoryBudget::new(8 << 20));
    let select = |r| ReadSelection::new([n, p], r, Selection::All).unwrap();
    let gap = select(Selection::Indices((0..n).filter(|&i| i != 120).collect()));
    let full = select(Selection::All);
    let expected = Values::F64(
        (0..n)
            .filter(|&i| i != 120)
            .flat_map(|i| (0..p).map(move |j| (j * n + i) as f64))
            .collect(),
    );
    let left = select(Selection::Range(0..120));
    let right = select(Selection::Range(121..n));
    let mut samples = [vec![], vec![], vec![]];
    for r in 0..6 {
        for variant in [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
            [1, 0, 2],
            [0, 2, 1],
        ][r]
        {
            let now = Instant::now();
            if variant == 2 {
                let mut reader = ctx.open(&src);
                let a = ctx.read(&mut reader, &left).unwrap();
                let b = ctx.read(&mut reader, &right).unwrap();
                let (Values::F64(av), Values::F64(bv)) = (a.values(), b.values()) else {
                    unreachable!()
                };
                let result = Values::F64([&av[..], &bv[..]].concat());
                let us = now.elapsed().as_micros();
                assert_eq!(result, expected);
                if r > 0 {
                    samples[variant].push(us);
                }
                continue;
            }
            let out = ctx
                .read(&mut ctx.open(&src), if variant == 0 { &gap } else { &full })
                .unwrap();
            let filtered;
            let result = if variant == 0 {
                out.values()
            } else {
                let Values::F64(v) = out.values() else {
                    unreachable!()
                };
                filtered = Values::F64([&v[..120 * p], &v[121 * p..]].concat());
                &filtered
            };
            let us = now.elapsed().as_micros();
            assert_eq!(result, &expected);
            if r > 0 {
                samples[variant].push(us);
            }
        }
    }
    println!("file gapped vs read+filter vs two ranges us {samples:?}");
}
