#![cfg(feature = "nifti")]
use flate2::{write::GzEncoder, Compression};
use fmri_data::{ArrayReader, MemoryBudget, NiftiSource, ReadSelection};
use std::{
    fs,
    io::{Read, Write},
};
#[test]
fn gzip() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("data.nii.gz");
    let mut b = vec![0u8; 352];
    b[0..4].copy_from_slice(&348i32.to_le_bytes());
    for (i, v) in [
        (40, 4i16),
        (42, 2),
        (44, 2),
        (46, 1),
        (48, 2),
        (70, 4),
        (72, 16),
        (254, 1),
    ] {
        b[i..i + 2].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in [
        (76, 1f32),
        (80, 2.),
        (84, 2.),
        (88, 2.),
        (108, 352.),
        (112, 1.),
        (280, 2.),
        (300, 2.),
        (320, 2.),
    ] {
        b[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    b[123] = 2;
    b[344..348].copy_from_slice(b"n+1\0");
    b.extend((1i16..9).flat_map(i16::to_le_bytes));
    let mut enc = GzEncoder::new(Vec::new(), Compression::none());
    enc.write_all(&b).unwrap();
    let raw = enc.finish().unwrap();
    for mode in ["clean", "corrupt_value", "truncated_trailer"] {
        let mut z = raw.clone();
        if mode == "corrupt_value" {
            let i = z.windows(16).position(|w| w == &b[352..]).unwrap();
            z[i] ^= 16;
        }
        if mode == "truncated_trailer" {
            z.truncate(z.len() - 8);
        }
        fs::write(&p, &z).unwrap();
        let checked = flate2::read::GzDecoder::new(&z[..]).read_to_end(&mut vec![]);
        let result = NiftiSource::new(&p, None, None).and_then(|s| {
            s.open_reader()?
                .read(&ReadSelection::all(s.shape())?, MemoryBudget::new(10000))
        });
        println!("{mode}: stream to EOF {checked:?}, fmri-data {result:?}");
    }
}
