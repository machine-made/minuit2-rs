//! Bad requests and bad objectives give errors or invalid fits, not panics.

use minuit2::{
    FCN, FCNGradient, FunctionMinimum, MnContours, MnMigrad, MnMinos, MnScan, ParameterError,
};

fn bowl(p: &[f64]) -> f64 {
    p[0] * p[0] + p[1] * p[1] + (p[2] - 1.0).powi(2)
}

/// A fit of `x` and `y` with a fixed `z`.
fn fit() -> FunctionMinimum {
    MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .add("z", 1.0, 0.1)
        .fix(2)
        .minimize(&bowl)
}

#[test]
fn minos_names_an_unknown_and_a_fixed_parameter() {
    let minimum = fit();
    let minos = MnMinos::new(&bowl, &minimum);
    assert!(minos.try_minos_error(1).is_ok_and(|e| e.is_valid()));
    assert_eq!(
        minos.try_minos_error(2).err(),
        Some(ParameterError::Fixed { index: 2 })
    );
    assert_eq!(
        minos.try_minos_error(usize::MAX).err(),
        Some(ParameterError::Unknown {
            index: usize::MAX,
            count: 3
        })
    );
}

#[test]
fn contour_checks_both_axes() {
    let minimum = fit();
    let contours = MnContours::new(&bowl, &minimum);
    let error = |x, y| contours.try_contour(x, y, 8).err();
    assert_eq!(error(0, 1), None);
    assert_eq!(error(0, 0), Some(ParameterError::Repeated { index: 0 }));
    assert_eq!(error(0, 2), Some(ParameterError::Fixed { index: 2 }));
    let unknown = ParameterError::Unknown { index: 3, count: 3 };
    assert_eq!(error(3, 0), Some(unknown));
    assert_eq!(error(0, 3), Some(unknown));
}

#[test]
fn scan_accepts_a_fixed_parameter_only_if_it_exists() {
    let minimum = fit();
    let scan = MnScan::new(&bowl, &minimum);
    assert!(scan.try_scan(2, 10, 0.0, 2.0).is_ok());
    assert_eq!(
        scan.try_scan(3, 10, 0.0, 2.0),
        Err(ParameterError::Unknown { index: 3, count: 3 })
    );
}

#[test]
fn messages_say_what_to_do() {
    let text = ParameterError::Fixed { index: 2 }.to_string();
    assert!(text.contains("release it and fit again"), "{text}");
    let text = ParameterError::Repeated { index: 0 }.to_string();
    assert!(text.contains("two different parameters"), "{text}");
}

/// An objective whose gradient has the given number of entries.
struct ShortGradient(usize);

impl FCN for ShortGradient {
    fn value(&self, p: &[f64]) -> f64 {
        bowl(p)
    }
}

impl FCNGradient for ShortGradient {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let mut gradient = vec![2.0 * p[0], 2.0 * p[1], 2.0 * (p[2] - 1.0)];
        gradient.truncate(self.0);
        gradient
    }
}

#[test]
fn a_gradient_without_every_free_parameter_gives_an_invalid_fit() {
    let fit = |entries| {
        MnMigrad::new()
            .add("x", 0.5, 0.1)
            .add("y", 0.5, 0.1)
            .add("z", 1.0, 0.1)
            .fix(2)
            .minimize_grad(&ShortGradient(entries))
    };
    for entries in [0, 1] {
        assert!(!fit(entries).is_valid(), "{entries} entries");
    }
    // The fixed parameter needs no derivative.
    for entries in [2, 3] {
        assert!(fit(entries).is_valid(), "{entries} entries");
    }
}
