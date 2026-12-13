use fmri_hrf::{
    hrf::{empirical_hrf_with_method, InterpolationMethod},
    regressor::neural_input_core,
};
use ndarray::array;
#[test]
fn temporal() {
    let t = array![0., 1., 2., 3., 4., 5.];
    let x = array![0., 0.5, 1.5, 2.5, 3.5, 4.5, 4.999999, 5.];
    for mode in [InterpolationMethod::Linear, InterpolationMethod::Cubic] {
        let h = empirical_hrf_with_method(&t, &t, None, None, mode).unwrap();
        println!(
            "linear HRF {mode:?} {:?}",
            h.evaluate(&x).unwrap().column(0).to_vec()
        );
    }
    for (start, end, res, ons) in [(0., 1., 0.3, 0.9), (1., 3., 1., 0.), (0., 2., 1., 2.5)] {
        let (t, y) = neural_input_core(&[ons], &[0.], &[1.], start, end, res).unwrap();
        println!(
            "impulse={ons} resolution={res} t={:?} y={:?}",
            t.to_vec(),
            y.to_vec()
        );
    }
    println!(
        "unequal inputs accepted={}",
        neural_input_core(&[1., 2.], &[0.], &[1., 1.], 0., 3., 1.).is_ok()
    );
}
