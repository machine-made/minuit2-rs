use minuit2::MinuitParameter;

fn main() {
    let mut param = MinuitParameter::new(0, "test", f64::NAN, 1.0);
    println!("value: {}", param.value());
    println!("is_nan: {}", param.value().is_nan());
    // NaN != NaN, so this should panic
    assert_eq!(param.value(), f64::NAN);
}
