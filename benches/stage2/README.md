# Stage-2 benchmark

`run.py` compares extended Rosenbrock, a diagonal quadratic with condition number 10⁴, and a Gaussian least-squares fit at n = 2, 5, 10, 20, 50. Each runner records 30 samples per problem, dimension, and gradient mode. The Gaussian data are deterministic and noise-free. Covariance is the optimizer estimate; distances are Euclidean (parameters) and Frobenius (covariance). Parallel throughput uses 32 independent 10-dimensional quadratic fits per sample.

Build the Rust example with `cargo build --release --example stage2 --features parallel` and build `root.cpp` against the bundled ROOT Minuit2 static libraries with `g++ -O3 -DNDEBUG -std=c++17`. Run `python3 benches/stage2/run.py` only in an exclusive LocalQ Slurm allocation with a memory request. The script writes `results.json` and `table.md` here.
