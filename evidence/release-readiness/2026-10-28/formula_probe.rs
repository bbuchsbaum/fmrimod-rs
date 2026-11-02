use fmri_design::{basis::polynomial::PolynomialBasis, formula::{Formula, FormulaContext, Term}};
fn main() {
    let ctx = FormulaContext::new();
    let conditions = vec!["A".to_string(), "AA".to_string(), "B".to_string()];
    for expression in ["missing > 3", "this is not a predicate", "condition == 'A' && condition == 'B'"] {
        println!("filter {expression:?}: {:?}", ctx.evaluate_where_clause(expression, &conditions));
    }
    let term = Term::new("x").with_basis(Box::new(PolynomialBasis::new(3)));
    println!("basis before clone: {}; after clone: {}", term.basis.is_some(), term.clone().basis.is_some());
    let terms = Formula::parse("poly(x, 3)").unwrap().to_terms().unwrap();
    println!("poly parsed degree: {:?}; attached basis: {}", terms[0].params.get("poly_degree"), terms[0].basis.is_some());
    let mut data = fmri_design::core::DataFrame::new();
    data.insert("onset", vec!["0", "1", "2", "3", "4"]);
    data.insert("duration", vec!["1", "1", "1", "1", "1"]);
    data.insert("x", vec!["1", "2", "3", "4", "5"]);
    let frame = fmri_design::sampling::uniform_sampling_frame(5, 1., Some(0.)).unwrap();
    let raw = fmri_design::formula::event_model("x", &data, frame.clone(), 1.).unwrap().generate_design_matrix().unwrap();
    let poly = fmri_design::formula::event_model("poly(x, 3)", &data, frame, 1.).unwrap().generate_design_matrix().unwrap();
    println!("raw shape: {:?}; poly(x,3) shape: {:?}; matrices identical: {}", raw.dim(), poly.dim(), raw == poly);
}
