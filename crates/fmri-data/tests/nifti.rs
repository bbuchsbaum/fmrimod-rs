#![cfg(feature = "nifti")]

use std::fs;

use flate2::{write::GzEncoder, Compression};
use fmri_data::{ArrayReader, MemoryBudget, NiftiSource, ReadSelection, Selection, Values};
use tempfile::tempdir;

fn put_i16(bytes: &mut [u8], offset: usize, value: i16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// Tiny NIfTI-1 single-file fixture. Values are x-fastest signed i16 frames.
fn fixture(units: u8, sform_code: i16, payload: &[i16]) -> Vec<u8> {
    let mut bytes = vec![0; 352];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    put_u16(&mut bytes, 40, 4);
    put_u16(&mut bytes, 42, 2);
    put_u16(&mut bytes, 44, 2);
    put_u16(&mut bytes, 46, 1);
    put_u16(&mut bytes, 48, 2);
    put_i16(&mut bytes, 70, 4); // int16
    put_i16(&mut bytes, 72, 16);
    put_f32(&mut bytes, 76, 1.0);
    put_f32(&mut bytes, 80, 2.0);
    put_f32(&mut bytes, 84, 2.0);
    put_f32(&mut bytes, 88, 2.0);
    put_f32(&mut bytes, 108, 352.0);
    put_f32(&mut bytes, 112, 2.0);
    put_f32(&mut bytes, 116, 0.5);
    bytes[123] = units;
    put_i16(&mut bytes, 254, sform_code);
    put_f32(&mut bytes, 280, 2.0);
    put_f32(&mut bytes, 300, 2.0);
    put_f32(&mut bytes, 320, 2.0);
    bytes[344..348].copy_from_slice(b"n+1\0");
    bytes.extend(payload.iter().flat_map(|v| v.to_le_bytes()));
    bytes
}

fn big_endian_fixture(payload: &[i16]) -> Vec<u8> {
    let mut bytes = fixture(2, 1, &[]);
    bytes[0..4].copy_from_slice(&348_i32.to_be_bytes());
    for (offset, value) in [(40, 4), (42, 2), (44, 2), (46, 1), (48, 2)] {
        bytes[offset..offset + 2].copy_from_slice(&(value as u16).to_be_bytes());
    }
    for (offset, value) in [(70, 4), (72, 16), (254, 1)] {
        bytes[offset..offset + 2].copy_from_slice(&(value as i16).to_be_bytes());
    }
    for (offset, value) in [
        (76, 1.0),
        (80, 2.0),
        (84, 2.0),
        (88, 2.0),
        (108, 352.0),
        (112, 2.0),
        (116, 0.5),
        (280, 2.0),
        (300, 2.0),
        (320, 2.0),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&(value as f32).to_be_bytes());
    }
    bytes.extend(payload.iter().flat_map(|v| v.to_be_bytes()));
    bytes
}

fn qform_fixture(b: f32, c: f32, d: f32, qfac: f32) -> Vec<u8> {
    let mut bytes = fixture(2, 0, &[0; 8]);
    put_i16(&mut bytes, 252, 1);
    put_f32(&mut bytes, 76, qfac);
    put_f32(&mut bytes, 256, b);
    put_f32(&mut bytes, 260, c);
    put_f32(&mut bytes, 264, d);
    bytes
}

fn source(path: &std::path::Path) -> NiftiSource {
    NiftiSource::new(path, Some(vec![3, 0, 2]), Some("native-toy".into())).unwrap()
}

fn assert_affine(actual: &[[f64; 4]; 4], expected: [[f64; 4]; 4]) {
    for (actual, expected) in actual.iter().flatten().zip(expected.iter().flatten()) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
}

#[test]
fn streamed_reader_preserves_order_scaling_and_gzip_parity() {
    let directory = tempdir().unwrap();
    let bytes = fixture(2, 1, &[0, 1, 2, 3, 10, 11, 12, 13]);
    let nii = directory.path().join("toy.nii");
    let gz = directory.path().join("toy.nii.gz");
    let big_endian = directory.path().join("toy-be.nii");
    fs::write(&nii, &bytes).unwrap();
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    std::io::Write::write_all(&mut encoder, &bytes).unwrap();
    fs::write(&gz, encoder.finish().unwrap()).unwrap();
    fs::write(
        &big_endian,
        big_endian_fixture(&[0, 1, 2, 3, 10, 11, 12, 13]),
    )
    .unwrap();

    let selection = ReadSelection::new(
        [2, 3],
        Selection::Indices(vec![1, 0]),
        Selection::Indices(vec![2, 0, 1]),
    )
    .unwrap();
    for path in [&nii, &gz, &big_endian] {
        let input = source(path);
        assert_eq!(input.shape(), [2, 3]);
        assert_eq!(input.space().dimensions(), [2, 2, 1]);
        assert_eq!(input.space().support(), &[3, 0, 2]);
        assert_eq!(
            input.space().affine(),
            &[
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        );
        let mut reader = input.open_reader().unwrap();
        assert_eq!(reader.dtype(), fmri_data::DType::F64);
        let block = reader.read(&selection, MemoryBudget::new(128)).unwrap();
        assert_eq!(
            block.values(),
            &Values::F64(vec![24.5, 26.5, 20.5, 4.5, 6.5, 0.5])
        );
    }
}

#[test]
fn gzip_member_checksum_and_trailer_are_verified_after_streaming_values() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("integrity.nii.gz");
    let payload = fixture(2, 1, &[0, 1, 2, 3, 10, 11, 12, 13]);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::none());
    std::io::Write::write_all(&mut encoder, &payload).unwrap();
    let clean = encoder.finish().unwrap();
    let selection = ReadSelection::all([2, 3]).unwrap();

    for (name, mut bytes) in [("corrupted", clean.clone()), ("truncated", clean)] {
        if name == "corrupted" {
            let position = bytes
                .windows(16)
                .position(|window| window == &payload[352..])
                .unwrap();
            bytes[position] ^= 16;
        } else {
            bytes.truncate(bytes.len() - 8);
        }
        fs::write(&path, bytes).unwrap();
        let input = source(&path);
        let mut reader = input.open_reader().unwrap();
        assert!(reader.read(&selection, MemoryBudget::new(128)).is_err());
    }
}

#[test]
fn invalid_geometry_is_rejected_before_values() {
    let directory = tempdir().unwrap();
    let no_units = directory.path().join("no-units.nii");
    let no_form = directory.path().join("no-form.nii");
    let oversized_metadata = directory.path().join("oversized-metadata.nii");
    fs::write(&no_units, fixture(0, 1, &[0; 8])).unwrap();
    fs::write(&no_form, fixture(2, 0, &[0; 8])).unwrap();
    let mut oversized = fixture(2, 1, &[0; 8]);
    put_f32(&mut oversized, 108, (352 + 1024 * 1024 + 1) as f32);
    fs::write(&oversized_metadata, oversized).unwrap();
    assert!(NiftiSource::new(&no_units, None, None).is_err());
    assert!(NiftiSource::new(&no_form, None, None).is_err());
    assert!(NiftiSource::new(&oversized_metadata, None, None).is_err());
}

#[test]
fn metadata_mutation_including_scaling_invalidates_the_source() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("mutable.nii");
    fs::write(&path, fixture(2, 1, &[0; 8])).unwrap();
    let input = source(&path);
    let mut changed = fixture(2, 1, &[0; 8]);
    put_f32(&mut changed, 112, 3.0);
    fs::write(&path, changed).unwrap();
    assert!(input.open_reader().is_err());
}

#[test]
fn unused_nan_calibration_metadata_does_not_invalidate_an_unchanged_source() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("nan-calibration.nii");
    let mut bytes = fixture(2, 1, &[0; 8]);
    put_f32(&mut bytes, 128, f32::NAN); // cal_min is not source semantics.
    fs::write(&path, bytes).unwrap();
    let input = source(&path);
    assert!(input.open_reader().is_ok());
}

#[test]
fn budget_is_checked_before_truncated_values_are_read() {
    let directory = tempdir().unwrap();
    let truncated = directory.path().join("truncated.nii");
    fs::write(&truncated, fixture(2, 1, &[])).unwrap();
    let input = source(&truncated);
    let mut reader = input.open_reader().unwrap();
    let selection = ReadSelection::all(input.shape()).unwrap();
    assert!(reader.read(&selection, MemoryBudget::new(0)).is_err());
    assert!(reader.read(&selection, MemoryBudget::new(128)).is_err());
}

#[test]
fn qform_accepts_standard_rotation_reflection_and_near_unit_quaternions() {
    let directory = tempdir().unwrap();
    let rotation = directory.path().join("qform-rotation.nii");
    let reflection = directory.path().join("qform-reflection.nii");
    let near_unit = directory.path().join("qform-near-unit.nii");
    let half_sqrt = 0.5_f32.sqrt();
    fs::write(&rotation, qform_fixture(0.0, 0.0, half_sqrt, 1.0)).unwrap();
    fs::write(&reflection, qform_fixture(0.0, 0.0, 0.0, -1.0)).unwrap();
    // The reference routine normalizes this slightly oversized quaternion.
    fs::write(&near_unit, qform_fixture(1.0000001, 0.0, 0.0, 0.0)).unwrap();

    assert_affine(
        source(&rotation).space().affine(),
        [
            [0.0, -2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    );
    assert_affine(
        source(&reflection).space().affine(),
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    );
    assert_affine(
        source(&near_unit).space().affine(),
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, -2.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    );
}

#[test]
fn typed_float_frames_match_scalar_provider_and_analytic_scaling() {
    use nifti::{NiftiObject, RandomAccessNiftiVolume, ReaderOptions};
    use std::io::Write;
    let dir = tempdir().unwrap();
    let payload = [0.1f32, 1e-8, -5.25, 1e6, 0.25, -3., 42., 123.125];
    for big in [false, true] {
        for compressed in [false, true] {
            for slope in [0f32, -1., 2.5] {
                let mut h = if big {
                    big_endian_fixture(&[])
                } else {
                    fixture(2, 1, &[])
                };
                for (offset, value) in [(70, 16i16), (72, 32i16)] {
                    h[offset..offset + 2].copy_from_slice(&if big {
                        value.to_be_bytes()
                    } else {
                        value.to_le_bytes()
                    });
                }
                for (offset, value) in [(112, slope), (116, 0.3f32)] {
                    h[offset..offset + 4].copy_from_slice(&if big {
                        value.to_be_bytes()
                    } else {
                        value.to_le_bytes()
                    });
                }
                for v in payload {
                    h.extend_from_slice(&if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    });
                }
                let path = dir.path().join(if compressed {
                    "float.nii.gz"
                } else {
                    "float.nii"
                });
                if compressed {
                    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
                    gz.write_all(&h).unwrap();
                    fs::write(&path, gz.finish().unwrap()).unwrap();
                } else {
                    fs::write(&path, h).unwrap();
                }
                let mut reader = source(&path).open_reader().unwrap();
                let selection = ReadSelection::new(
                    reader.shape(),
                    Selection::Indices(vec![1, 0]),
                    Selection::Indices(vec![2, 0]),
                )
                .unwrap();
                let cost = reader.estimate(&selection).unwrap();
                let block = reader
                    .read(&selection, MemoryBudget::new(cost.peak_bytes))
                    .unwrap();
                let Values::F64(values) = block.into_values() else {
                    panic!()
                };
                let reference = ReaderOptions::new().read_file(&path).unwrap();
                for (i, (t, position)) in [(1usize, 2usize), (1, 3), (0, 2), (0, 3)]
                    .into_iter()
                    .enumerate()
                {
                    let raw = payload[t * 4 + position] as f64;
                    let expected = if slope == 0. {
                        raw
                    } else {
                        raw * slope as f64 + 0.3f32 as f64
                    };
                    assert_eq!(values[i].to_bits(), expected.to_bits());
                    let scalar = reference
                        .volume()
                        .get_f64(&[(position % 2) as u16, (position / 2) as u16, 0, t as u16])
                        .unwrap();
                    assert_eq!(values[i].to_bits(), scalar.to_bits());
                }
            }
        }
    }
}

#[test]
fn verified_source_detects_unchanged_header_with_replaced_values() {
    use sha2::{Digest, Sha256};

    let temp = tempdir().unwrap();
    let path = temp.path().join("runs.nii");
    let original = fixture(2, 1, &(0..24).collect::<Vec<_>>());
    fs::write(&path, &original).unwrap();
    let digest = format!("{:x}", Sha256::digest(&original));
    let source = source(&path).with_sha256(&digest).unwrap();
    let selection = ReadSelection::all(source.shape()).unwrap();
    let mut reader = source.open_reader().unwrap();
    let budget = MemoryBudget::new(4096);
    reader.read(&selection, budget).unwrap();
    let mut mutated = original;
    mutated[352] ^= 1;
    fs::write(&path, mutated).unwrap();
    let error = reader.read(&selection, budget).unwrap_err();
    assert!(error.to_string().contains("content SHA-256 changed"));
}

#[test]
fn typed_t_export_preserves_zero_and_marks_undefined_values() {
    use fmri_data::write_nifti_t_map;
    use nifti::{IntoNdArray, NiftiObject, ReaderOptions};

    let directory = tempdir().unwrap();
    let input = directory.path().join("input.nii");
    fs::write(&input, fixture(2, 1, &[0; 8])).unwrap();
    let space = source(&input);
    let path = directory.path().join("t.nii.gz");
    let values = [0.0, f64::NAN, -2.0];
    for df in [0, 16_777_217] {
        assert!(
            write_nifti_t_map(&path, space.space(), &values, df, MemoryBudget::new(32)).is_err()
        );
        assert!(!path.exists());
    }
    assert!(write_nifti_t_map(&path, space.space(), &values, 18, MemoryBudget::new(31)).is_err());
    assert!(!path.exists());

    write_nifti_t_map(&path, space.space(), &values, 18, MemoryBudget::new(32)).unwrap();
    let image = ReaderOptions::new().read_file(&path).unwrap();
    let header = image.header();
    assert_eq!((header.intent_code, header.intent_p1), (3, 18.0));
    assert_eq!((header.intent_p2, header.intent_p3), (0.0, 0.0));
    let observed = image.into_volume().into_ndarray::<f64>().unwrap();
    assert_eq!(observed[[1, 1, 0]], 0.0);
    assert_eq!(observed[[0, 1, 0]], -2.0);
    assert!(observed[[0, 0, 0]].is_nan());
    assert!(observed[[1, 0, 0]].is_nan());
    assert!(write_nifti_t_map(&path, space.space(), &values, 18, MemoryBudget::new(32)).is_err());
}
