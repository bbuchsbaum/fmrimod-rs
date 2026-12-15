use fmri_splines::{
    basis::spline_design_matrix_uniform_deriv as design, Array1, InterpolationSpline, Spline,
};
#[test]
fn basis() {
    for end in [1., 2.] {
        let k = Array1::from(vec![0., 0., 0., 0., end, end, end, end]);
        println!(
            "cubic end={end}: {:?}",
            design(&k, &[0., 0.5 * end, end], 4, 2)
        );
    }
    let t = [0., 1., 2., 3., 4., 5.];
    let h = InterpolationSpline::new(&t, &t, 4).unwrap();
    for v in [0., 1.5, 3.75, 4.999999, 5.] {
        println!(
            "linear x={v} scalar={:?} vector={:?}",
            h.evaluate(v),
            std::panic::catch_unwind(|| h.predict(&[v]).map(|o| o.y[0]))
        );
    }
}
