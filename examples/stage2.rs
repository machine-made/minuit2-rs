//! Stage-2 benchmark executable. Run only under an exclusive `LocalQ` allocation.
use minuit2::{FCN, FCNGradient, MnMigrad};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn index_float(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("benchmark dimensions fit in u32"))
}

struct Problem {
    kind: &'static str,
    n: usize,
    calls: AtomicUsize,
    grads: AtomicUsize,
}
impl Problem {
    fn new(kind: &'static str, n: usize) -> Self {
        Self {
            kind,
            n,
            calls: AtomicUsize::new(0),
            grads: AtomicUsize::new(0),
        }
    }
    fn value_raw(&self, p: &[f64]) -> f64 {
        match self.kind {
            "rosenbrock" => p
                .windows(2)
                .map(|w| (1.0 - w[0]).powi(2) + 100.0 * (w[1] - w[0] * w[0]).powi(2))
                .sum(),
            "quadratic" => p
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let scale = 1e4_f64.powf(index_float(i) / index_float(self.n - 1));
                    scale * (x - 1.0).powi(2)
                })
                .sum(),
            "gaussian" => p
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let target = 0.25 + 0.5 * index_float(i) / index_float(self.n);
                    [-0.5, 0.0, 0.5]
                        .iter()
                        .map(|offset| {
                            let t = target + offset;
                            ((-0.5 * (t - x).powi(2)).exp() - (-0.5 * (t - target).powi(2)).exp())
                                .powi(2)
                        })
                        .sum::<f64>()
                })
                .sum(),
            _ => unreachable!(),
        }
    }
}
impl FCN for Problem {
    fn value(&self, p: &[f64]) -> f64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.value_raw(p)
    }
}
impl FCNGradient for Problem {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        self.grads.fetch_add(1, Ordering::Relaxed);
        match self.kind {
            "rosenbrock" => {
                let mut g = vec![0.0; self.n];
                for i in 0..self.n - 1 {
                    let d = p[i + 1] - p[i] * p[i];
                    g[i] += -2.0 * (1.0 - p[i]) - 400.0 * p[i] * d;
                    g[i + 1] += 200.0 * d;
                }
                g
            }
            "quadratic" => p
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    2.0 * 1e4_f64.powf(index_float(i) / index_float(self.n - 1)) * (x - 1.0)
                })
                .collect(),
            "gaussian" => p
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let target = 0.25 + 0.5 * index_float(i) / index_float(self.n);
                    [-0.5, 0.0, 0.5]
                        .iter()
                        .map(|offset| {
                            let t = target + offset;
                            let m = (-0.5 * (t - x).powi(2)).exp();
                            2.0 * (m - (-0.5 * (t - target).powi(2)).exp()) * m * (t - x)
                        })
                        .sum()
                })
                .collect(),
            _ => unreachable!(),
        }
    }
}
fn fit(kind: &'static str, n: usize, analytic: bool) -> String {
    let p = Problem::new(kind, n);
    let mut migrad = MnMigrad::new();
    for i in 0..n {
        migrad = migrad.add(
            format!("p{i}"),
            if kind == "rosenbrock" { -0.5 } else { 0.5 },
            0.1,
        );
    }
    let start = Instant::now();
    let min = if analytic {
        migrad.minimize_grad(&p)
    } else {
        migrad.minimize(&p)
    };
    let elapsed = start.elapsed().as_nanos();
    let cov = min.user_state().covariance().map(|c| {
        (0..n)
            .map(|i| (0..n).map(|j| c.get(i, j)).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    });
    serde_json::json!({
        "side":"rust", "problem":kind, "n":n, "analytic":analytic,
        "ns":elapsed, "nfcn":min.nfcn(),
        "value_calls":p.calls.load(Ordering::Relaxed),
        "ngrad":p.grads.load(Ordering::Relaxed), "valid":min.is_valid(),
        "fval":min.fval(), "params":min.params(), "covariance":cov
    })
    .to_string()
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "parallel" {
        let workers: usize = args[2].parse().unwrap();
        let fits: usize = args[3].parse().unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let start = Instant::now();
        pool.install(|| {
            use rayon::prelude::*;
            (0..fits).into_par_iter().for_each(|_| {
                let _ = fit("quadratic", 10, false);
            });
        });
        println!(
            "{{\"parallel\":{workers},\"fits\":{fits},\"ns\":{}}}",
            start.elapsed().as_nanos()
        );
    } else {
        let kind: &'static str = match args[1].as_str() {
            "rosenbrock" => "rosenbrock",
            "quadratic" => "quadratic",
            "gaussian" => "gaussian",
            _ => panic!("unknown problem"),
        };
        let n: usize = args[2].parse().unwrap();
        assert!([2, 5, 10, 20, 50].contains(&n));
        println!("{}", fit(kind, n, args[3] == "analytic"));
    }
}
