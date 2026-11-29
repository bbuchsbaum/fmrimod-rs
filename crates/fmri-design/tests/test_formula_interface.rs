//! Integration tests for the formula interface.

use fmri_design::core::DataFrame;
use fmri_design::events::EventTerm;
use fmri_design::formula::{event_model, parse_formula, EventModelBuilder};
use fmri_design::sampling::{SamplingFrame, SamplingFrameExt};
use fmri_design::types::EventType;

fn create_test_data() -> DataFrame {
    let mut data = DataFrame::new();

    // Event timing
    data.insert("onset", vec!["1.0", "5.0", "10.0", "15.0"]);
    data.insert("duration", vec!["2.0", "2.0", "2.0", "2.0"]);

    // Categorical event
    data.insert("condition", vec!["A", "B", "A", "B"]);

    // Continuous event
    data.insert("rating", vec!["3.5", "4.2", "2.8", "4.5"]);
    data.insert("RT", vec!["3.5", "4.2", "2.8", "4.5"]);

    // Covariates
    data.insert("motion_x", vec!["0.1", "-0.2", "0.3", "-0.1"]);

    data
}

#[test]
fn test_simple_formula() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("hrf(condition)", &data, sampling_frame, 2.0).unwrap();

    assert_eq!(model.n_events(), 1);
}

#[test]
fn test_multiple_events_formula() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("hrf(condition) + hrf(rating)", &data, sampling_frame, 2.0).unwrap();

    assert_eq!(model.n_events(), 2);
}

#[test]
fn test_interaction_formula() {
    let mut data = create_test_data();
    data.insert("block", vec!["1", "1", "2", "2"]);

    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("hrf(condition:block)", &data, sampling_frame, 2.0).unwrap();

    assert_eq!(model.n_events(), 1);
}

#[test]
fn test_formula_with_covariates() {
    let mut data = DataFrame::new();
    data.insert(
        "onset",
        vec![
            "0.0", "2.0", "4.0", "6.0", "8.0", "10.0", "12.0", "14.0", "16.0", "18.0",
        ],
    );
    data.insert("duration", vec!["1.0"; 10]);
    data.insert(
        "condition",
        vec!["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    );
    data.insert(
        "motion_x",
        vec![
            "0.1", "-0.2", "0.3", "-0.1", "0.2", "-0.3", "0.1", "0.0", "-0.1", "0.2",
        ],
    );
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model(
        "hrf(condition) + covariate(motion_x)",
        &data,
        sampling_frame,
        2.0,
    )
    .unwrap();

    // Should have 2 events: condition + motion_x
    assert_eq!(model.n_events(), 2);
}

#[test]
fn test_formula_with_lhs() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model(
        "onset ~ hrf(condition) + hrf(rating)",
        &data,
        sampling_frame,
        2.0,
    )
    .unwrap();

    assert_eq!(model.n_events(), 2);
}

#[test]
fn test_event_model_builder() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = EventModelBuilder::new()
        .tr(2.0)
        .data(data)
        .sampling_frame(sampling_frame)
        .formula("hrf(condition)")
        .unwrap()
        .build()
        .unwrap();

    assert_eq!(model.n_events(), 1);
}

#[test]
fn test_parse_formula() {
    // Test that formula parsing works
    let terms = parse_formula("hrf(condition) + rating").unwrap();
    assert_eq!(terms.len(), 2);

    let terms = parse_formula("condition:block").unwrap();
    assert_eq!(terms.len(), 1);
    assert!(terms[0].is_interaction());
}

#[test]
fn test_hrf_with_type() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("hrf(condition, hrf=\"gamma\")", &data, sampling_frame, 2.0).unwrap();

    assert_eq!(model.n_events(), 1);
}

#[test]
fn test_design_matrix_generation() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("hrf(condition)", &data, sampling_frame, 2.0).unwrap();

    let dm = model.generate_design_matrix().unwrap();

    // Should have 10 time points (20s / 2s TR)
    assert_eq!(dm.nrows(), 10);

    // Should have columns for each level of condition
    assert!(dm.ncols() >= 2);
}

#[test]
fn test_bare_terms_resolve_against_event_columns() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model("condition + RT", &data, sampling_frame, 2.0).unwrap();

    assert_eq!(model.n_events(), 2);

    let condition_term = model.events()[0]
        .as_any()
        .downcast_ref::<EventTerm>()
        .unwrap();
    let rt_term = model.events()[1]
        .as_any()
        .downcast_ref::<EventTerm>()
        .unwrap();

    assert_eq!(
        condition_term.events()[0].event_type(),
        EventType::Categorical
    );
    assert_eq!(rt_term.events()[0].event_type(), EventType::Continuous);

    let dm = model.generate_design_matrix().unwrap();
    assert_eq!(dm.nrows(), 10);
    assert_eq!(dm.ncols(), 3);
}

#[test]
fn test_nested_hrf_basis_and_dataframe_dimensions() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    let model = event_model(
        "onset ~ hrf(condition, basis=\"spmg3\") + hrf(RT)",
        &data,
        sampling_frame,
        2.0,
    )
    .unwrap();

    let dm = model.generate_design_matrix().unwrap();

    assert_eq!(model.n_events(), 2);
    assert_eq!(dm.nrows(), 10);
    assert_eq!(dm.ncols(), 7);
    assert_eq!(model.column_names().len(), 7);
}

#[test]
fn test_invalid_formula() {
    let data = create_test_data();
    let sampling_frame = SamplingFrame::from_duration(20.0, 2.0);

    // Missing event should fail
    assert!(event_model("hrf(nonexistent)", &data, sampling_frame, 2.0).is_err());

    // This might not fail immediately if we create a default event
    // but it's good to have the test structure
}

#[test]
fn test_empty_formula() {
    let result = parse_formula("");
    assert!(result.is_err());
}

#[test]
fn unsupported_term_options_cannot_produce_a_design() {
    use fmri_design::basis::PolynomialBasis;
    use fmri_design::formula::{event_model::EventModelBuilder, FormulaContext, Term};
    let mut data = fmri_design::core::DataFrame::new();
    data.insert("onset", vec!["0", "1", "2", "3", "4"]);
    data.insert("duration", vec!["1", "1", "1", "1", "1"]);
    data.insert("x", vec!["1", "2", "3", "4", "5"]);
    let frame = fmri_design::sampling::uniform_sampling_frame(5, 1., Some(0.)).unwrap();
    for expression in [
        "poly(x, 3)",
        "x@bs(4)",
        "x |> scale",
        "hrf(x, duration=2)",
        "hrf(x, 3)",
        "hrf(x, hrf=true)",
        "trialwise()",
        "covariate(poly(x, 2))",
    ] {
        assert!(
            event_model(expression, &data, frame.clone(), 1.).is_err(),
            "{expression}"
        );
    }
    let plain = event_model("x", &data, frame.clone(), 1.)
        .unwrap()
        .generate_design_matrix()
        .unwrap();
    assert_eq!(plain.column(0).to_vec(), [1., 2., 3., 4., 5.]);
    let term = Term::new("x").with_basis(Box::new(PolynomialBasis::new(3)));
    let clone = term.clone();
    let values = ndarray::array![1., 2., 3., 4., 5.];
    assert_eq!(
        term.basis
            .as_ref()
            .unwrap()
            .evaluate(&values.view())
            .unwrap(),
        clone
            .basis
            .as_ref()
            .unwrap()
            .evaluate(&values.view())
            .unwrap()
    );
    assert!(EventModelBuilder::new()
        .data(data.clone())
        .sampling_frame(frame)
        .add_term(clone)
        .build()
        .is_err());
    let context = FormulaContext::with_dataframe(data);
    assert!(fmri_design::formula::parse_formula_with_context("poly(x, 3)", &context).is_err());
}

#[test]
fn formula_context_consumes_the_whole_predicate() {
    use fmri_design::formula::{FormulaContext, Variable};
    let mut ctx = FormulaContext::new();
    ctx.add_variable("x", Variable::Numeric(ndarray::array![-0.5, 1., 2.]));
    ctx.add_variable("short", Variable::Numeric(ndarray::array![1.]));
    let labels = vec!["A".into(), "AA".into(), "B".into()];
    assert_eq!(
        ctx.evaluate_where_clause("condition == 'A'", &labels)
            .unwrap(),
        [true, false, false]
    );
    assert_eq!(
        ctx.evaluate_where_clause("x > -0.5", &labels).unwrap(),
        [false, true, true]
    );
    for predicate in [
        "missing > 3",
        "not a predicate",
        "condition == 'A' && condition == 'B'",
        "short > 0",
        "x > inf",
        "x > 1 suffix",
        "unknown != 'A'",
    ] {
        assert!(
            ctx.evaluate_where_clause(predicate, &labels).is_err(),
            "{predicate}"
        );
    }
}
