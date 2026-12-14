"""Compile the actual scalar update with and without LLVM vectorization."""
from pathlib import Path
import json
import subprocess as sp
import tempfile

src = Path("crates/fmri-group/src/meta_regression.rs").read_text()
kernel = src[
    src.index("    fn intercept(") : src.index(
        "    #[allow(clippy::too_many_arguments)]\n    fn update("
    )
]
code = (
    src[src.index("fn sum(values:") : src.index("#[derive(Debug)]\nstruct WeightedFit")]
    + """
#[derive(Default)]
struct Fit{
 weights: Vec<f64>, coefficients: Vec<f64>, standardized: Vec<f64>,
 column_scales: Vec<f64>, q:f64, derivative_magnitude:f64, variance_scale:f64,
 diagonal_ratio:f64, scalar_sum:Option<f64>, r:[[f64;1];1]
}
impl Fit{
"""
    + kernel.replace("if self.r.nrows() != 1 {", "if false {")
    .replace("DMatrix::zeros(1, 1)", "[[0.;1];1]")
    .replace("self.r[(0, 0)]", "self.r[0][0]")
    + """
}
fn main(){
 let n=100;
 let y:Vec<_>=(0..n).map(|i|(i as f64).sin()).collect();
 let v:Vec<_>=(0..n).map(|i|0.1+i as f64/110.).collect();
 let mut a=Fit::default();
 let now=std::time::Instant::now();
 let mut s=0.;
 for i in 0..200000{
    assert!(a.intercept(std::hint::black_box(&y),&v,(i%31) as f64/31.,1.));
    s+=a.q+a.derivative_magnitude;
    std::hint::black_box(&a);
 }
 println!("{} {}",s,now.elapsed().as_secs_f64());
}
"""
)
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p / "bench.rs").write_text(code)
    for name, flags in [
        ("auto", []),
        ("disabled", ["-Cno-vectorize-loops", "-Cno-vectorize-slp"]),
    ]:
        sp.run(["rustc", "-O", "bench.rs", "-o", name, *flags], cwd=p, check=True)
    data = []
    for i in range(6):
        for name in ["auto", "disabled"][:: (-1) ** i]:
            checksum, secs = sp.check_output([p / name], text=True).split()
            data.append(
                dict(variant=name, trial=i, checksum=checksum, seconds=float(secs))
            )
    assert len({x["checksum"] for x in data}) == 1
    print(json.dumps(data, indent=2))
