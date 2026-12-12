//! Matrix backend selection. Both backends use f64 without changing rank policy.
use ndarray::{linalg::general_mat_mul, ArrayView2, ArrayViewMut2};

/// Backend for the two prepared-fit matrix products.
/// Accelerate is available with the `accelerate` feature on macOS. Strided
/// inputs that cannot be passed directly to CBLAS use the portable kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatrixBackend {
    #[cfg_attr(not(all(feature = "accelerate", target_os = "macos")), default)]
    Portable,
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[default]
    Accelerate,
}
impl MatrixBackend {
    pub(crate) fn multiply(
        self,
        a: ArrayView2<'_, f64>,
        b: ArrayView2<'_, f64>,
        mut c: ArrayViewMut2<'_, f64>,
    ) {
        assert_eq!(a.ncols(), b.nrows());
        assert_eq!(c.dim(), (a.nrows(), b.ncols()));
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if self == Self::Accelerate && c.is_standard_layout() {
            if let (Ok(m), Ok(n), Ok(k), Some((ta, lda)), Some((tb, ldb))) = (
                i32::try_from(a.nrows()),
                i32::try_from(b.ncols()),
                i32::try_from(a.ncols()),
                input_layout(a.dim(), a.strides()),
                input_layout(b.dim(), b.strides()),
            ) {
                // SAFETY: The flags and positive leading dimensions describe
                // exactly the two borrowed views in row-major CBLAS. The
                // logical shapes match, all dimensions fit the LP64 ABI, and
                // the contiguous output exclusively borrows m*n elements.
                unsafe {
                    cblas_dgemm(
                        101,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        1.,
                        a.as_ptr(),
                        lda,
                        b.as_ptr(),
                        ldb,
                        0.,
                        c.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
        }
        general_mat_mul(1., &a, &b, 0., &mut c);
    }
}

// CBLAS uses the physical distance between the starts of consecutive rows.
// A Fortran-layout view is the transpose of a row-major physical matrix.
// Reject negative strides, broadcasts, empty views and unrepresentable lda.
#[cfg(any(test, all(feature = "accelerate", target_os = "macos")))]
fn input_layout((rows, cols): (usize, usize), strides: &[isize]) -> Option<(i32, i32)> {
    const NO_TRANSPOSE: i32 = 111;
    const TRANSPOSE: i32 = 112;
    if rows == 0 || cols == 0 {
        return None;
    }
    match *strides {
        [leading, 1] if leading > 0 && leading as usize >= cols => {
            Some((NO_TRANSPOSE, i32::try_from(leading).ok()?))
        }
        [1, leading] if leading > 0 && leading as usize >= rows => {
            Some((TRANSPOSE, i32::try_from(leading).ok()?))
        }
        _ => None,
    }
}

#[test]
fn layouts_respect_physical_leading_dimensions() {
    assert_eq!(input_layout((300, 128), &[8192, 1]), Some((111, 8192)));
    assert_eq!(input_layout((32, 300), &[1, 32]), Some((112, 32)));
    assert_eq!(input_layout((1, 4), &[1, 1]), Some((112, 1)));
    assert_eq!(input_layout((4, 1), &[1, 1]), Some((111, 1)));
    assert_eq!(input_layout((0, 4), &[4, 1]), None);
    assert_eq!(input_layout((2, 4), &[3, 1]), None);
    assert_eq!(input_layout((2, 4), &[1, 1]), None);
    for strides in [[-8, 1], [8, -1], [8, 2], [0, 1], [1, 0]] {
        assert_eq!(input_layout((2, 4), &strides), None);
    }
    #[cfg(target_pointer_width = "64")]
    assert_eq!(input_layout((2, 4), &[i32::MAX as isize + 1, 1]), None);
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_dgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}
