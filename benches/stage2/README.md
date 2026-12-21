# Stage-2 benchmark

`run.py` compares extended Rosenbrock, a diagonal quadratic with condition number 10⁴, and a Gaussian least-squares fit at n = 2, 5, 10, 20, 50. Each runner records 30 samples per problem, dimension, and gradient mode. The Gaussian data are deterministic and noise-free. Covariance is the optimizer estimate; distances are Euclidean (parameters) and Frobenius (covariance). Parallel throughput uses 32 independent 10-dimensional quadratic fits per sample.

Build the Rust example with `cargo build --release --example stage2 --features parallel` and build `root.cpp` against the bundled ROOT Minuit2 static libraries with `g++ -O3 -DNDEBUG -std=c++17`. Run `python3 benches/stage2/run.py` only in an exclusive LocalQ Slurm allocation with a memory request. The script writes `results.json` and `table.md` here.

## Accuracy reading

For converged cells, use a comparison tolerance of 1e-4 in Euclidean parameter distance and 1e-3 in relative Frobenius covariance distance (absolute covariance distance divided by the C++ covariance norm). All quadratic and Gaussian cells, plus Rosenbrock n = 2 and 5, meet those limits. Larger Rosenbrock runs are sensitive to the default Migrad stopping and call limits:

- At n = 10 with numerical derivatives, Rust and C++ return valid minima with parameter distance 0.00396 and relative covariance distance 0.00989; their objective values are 1.28e-5 and 2.74e-5, respectively.
- At n = 20 and 50 with numerical derivatives, neither side reports a valid minimum. At n = 20, the call counts are 4,201 (C++) and 4,235 (Rust) against the 4,200 default limit; both covariance estimates are missing. At n = 50, counts are 17,776 and 17,766 against the 17,700 default limit. The parameter distance is 0.0886; Rust has no covariance estimate.
- At n = 20 with analytical gradients, the parameter distance is 0.00450 and the relative covariance distance is 0.0446; objective values are 9.34e-5 (C++) and 8.75e-5 (Rust). At n = 50, these distances are 0.000956 and 0.0719; objective values are 6.64e-5 and 1.06e-4. Both sides report valid minima. These are different stopping points and local covariance estimates, rather than an exact covariance parity result.

The tolerance is a reporting threshold for this benchmark, not a modification to the library's numerical acceptance criteria. `results.json` holds the raw parameters, covariance matrices, validity flags, and all 30 samples' summary statistics.
