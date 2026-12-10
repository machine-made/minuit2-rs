use arbitrary::Arbitrary;

#[derive(Debug, Arbitrary)]
struct FuzzInput {
    name: String,
    value: f64,
    error: f64,
    lower_limit: Option<f64>,
    upper_limit: Option<f64>,
    is_const: bool,
    fix_after_create: bool,
    release_after_fix: bool,
    set_new_value: Option<f64>,
    set_new_error: Option<f64>,
    set_new_limits: Option<(f64, f64)>,
    remove_limits: bool,
}

fn main() {
    let data = [0x29,0x00,0x00,0x00,0x00,0x00,0xff,0xff,0xff,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x29,0x00,0x00,0x00,0x00];
    let mut u = arbitrary::Unstructured::new(&data);
    let input: FuzzInput = u.arbitrary().unwrap();
    println!("{:#?}", input);
}
