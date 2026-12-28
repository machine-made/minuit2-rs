# Changelog

## Unreleased

- Added optional Python `grad`, `g2` and `hessian` callbacks for Migrad. Existing fit parameters with those names take precedence. Python callback errors now propagate to the caller
- Added Python derivative counts, named covariance entries, correlations, and analytical Hesse at the current point, also after a parameter edit, with a gradient and Hessian
- Fixed Hesse with a supplied gradient and Hessian no longer reports a valid result where the function value is not finite
- Added `FCN::second_derivative_always_vanishes` for objectives with known zero mixed derivatives. Numerical Hesse saves one call for each declared pair. The default still evaluates every pair
- Improved Migrad and Hesse reuse storage across objective calls and derivative probes. Migrad updates the covariance in one pass without forming temporary matrices. Adding a parameter no longer rebuilds the full index
- Improved Hesse builds the external covariance and computes global correlations only once on success
- Fixed `MnContours` checks a correction when a chord midpoint is already near the requested level on unbounded axes. Dense contours can have different vertices and call counts. On a circle with 64 points, the largest error in the objective falls from 0.00961 to below 0.001
- Fixed `MnLeastSquares` accepts a tolerance of zero, and a fit without free parameters, for any call limit. Both were reported as not valid. With a tolerance of zero, the fit now ends at the same smallest stopping value as Migrad
- Fixed `MnLeastSquares` accepts a parameter that moves far from its start but stays within its own error. The result was right, but `FunctionMinimum::is_unproven` was set. You notice this if a parameter has a weak effect or a very small unit
- Fixed `MnLeastSquares` no longer tries a very distant value for a parameter with almost no effect and no limits
- Fixed the calls that `MnLeastSquares` takes to test a result of Migrad no longer reduce the calls of the next Migrad
- Changed `MnLeastSquares::max_fcn` is the limit of the whole fit. Before, each of its up to five stages had this limit. The default is now 5 times that of Migrad, so a fit without your own limit gives the same result with the same calls. If you set a limit and the fit now ends at it, raise it, up to 5 times
- Fixed the example `cern_dimuon` finds the J/psi peak at 3.097 GeV. Its background was measured from 91 GeV, so the fit left the peak for a broad bump. The stored results and figures of the four data examples are new. The parameter errors for the NIST data set Hahn1 were too small there, by up to 3.8 times, #67
- Changed `mise run check` also runs the checks of the web page. A new test there makes sure that the best fit lies inside each of its contours, in all five examples
- Fixed `MnLeastSquares` finds the directions for its test of a minimum more exactly if parameters are strongly correlated. nalgebra 0.33 lost digits in the eigenvectors, and 0.34.2 fixes it. The other results do not change. The crate now needs nalgebra 0.34.2
- Changed the public functions that take or return vectors and matrices, such as `MinimumError::matrix`, use nalgebra 0.34. A crate that uses these types with nalgebra 0.33 must upgrade too, so the next version is 0.9.0
- Changed The optional `python` feature uses PyO3 0.30 and Rust `numpy` 0.30. Downstream crates using PyO3 0.29 in the same Cargo graph need to upgrade to 0.30 to enable this feature. By Christoph Deil (@cdeil), #68
- Fixed The ROOT differential report command accepts an output directory outside the checkout. By Christoph Deil (@cdeil), #69
- Fixed The summary of the ROOT comparison names the files in the chosen output directory. It always named `reports/verification`
- Fixed a scan uses the range that it gets, also if its ends are closer than 1e-15. For parameters with very small values, it took twice the error around the current value instead. Only equal ends mean that now

## 0.8.1

### Changed default results

Two corrections change results without a change in your code.

- Fixed In fits with two parameters, `MnContours` puts the points of a narrow contour that bends, such as a curved valley, in the right order, and finds missing ones. The search of ROOT can jump to the other side of the valley there. A test has 4,000 valleys with two parameters, from straight to strongly bent. The order was wrong in 474 contours, and in 522 with ROOT. Many others had fewer points than requested. Now 3,998 contours are complete and in order, and 2 have no points because MINOS fails. A bent contour takes more calls: 214 instead of 174 for a slight bend, and about 2,000 instead of 440 for the strongest. Without a bend, the calls are the same as before, unless the search finds no more points. With more fitted parameters, a few contours can still have points in the wrong order. A contour that a parameter limit cuts keeps the old search. You notice this if you draw contours of two strongly related parameters with a curved relation, or if you count or limit the calls of a contour
- Fixed A parameter with two limits no longer rounds past a limit by the last digit. ROOT computes this value with more digits. A cost function with a logarithm or a square root could get a value outside its range there. You notice this only in a fit with a parameter that has two limits: such a cost function no longer returns NaN at the limit, and other results can differ in the last digits

### New, and other fixes

- Added `MnLeastSquares` fits a function that returns all residuals. It is opt-in. ROOT does not have it. Migrad is unchanged. It tests the second derivatives before it ends, so a start at a maximum or a saddle is not the result, for example 0 for a parameter that is only used as its square. A result that it cannot show to be a minimum is not valid, also not after `MnHesse`, and `FunctionMinimum::is_unproven` names this case. With default settings it reaches the certified values and standard deviations of all 26 committed NIST fits, where a single Migrad run reaches the values of 22. With parameter limits it usually takes more calls than Migrad. `SumOfSquares` passes the same function to Hesse, MINOS and contours. A valid result can still be wrong, as with every local search. The test has 27,000 random fits, most from a start at 0, and a second fit from a point next to each result. In 7 of them, the first fit was valid, but the second got clearly lower. With Migrad it was 1,852
- Added `MnScan::scan_while` ends a scan early, for example after an error in the cost function or to cancel a long scan
- Fixed `Fit.scan` in the browser package ends at the first error of the cost function. The error did arrive, but only after a walk over the rest of the grid

## 0.8.0

- Fixed Migrad goes on from a limit at which the function falls towards the inside. The gradient in internal coordinates is zero there too, so Migrad stopped and reported a valid fit, as ROOT does. In 12,000 random fits this happened in 109, and now 96 of them end at a lower point inside the limits, 12 stay close to the limit, and 1 is not valid. No right fit lost its validity. MINOS and `MnContours` use the same search for their refits: in 3,000 random fits, 31 MINOS errors were wrong, and now 1 is. Of the other fits, 68 take up to 8 more calls. A fit that comes back to the wrong limit is above the EDM limit, so it is not valid. With a gradient from the user, a slope close to zero at a limit is checked too, with up to 8 calls. A fit whose calls run out during this check reports its call limit and is not valid
- Changed `MnMinimize` counts the calls of Migrad, Simplex and the second Migrad together, and one call limit holds for all of them, as in ROOT. Each step had its own limit, so a limit of 200 calls allowed up to 654. In 2,400 difficult fits with the default limit, 2,150 are now valid (ROOT: 2,149), and 2,364 were before, #88. A higher `max_fcn` brings the others back. `nfcn` now reports every call; it left out all steps but one
- Fixed `MnContours` gives a point only once if two ends of the contour are the same point or closer than a thousandth of its width, for example when the best fit is at a limit or the correlation is above 0.999. The free places go to other points of the contour, so such a contour can take more calls
- Known limit, not new: if a narrow contour bends by more than its own width, `MnContours` can return some points in the wrong order, so a line through them jumps across the contour. Every point is on the level. In a test with 4,000 valleys, from straight to strongly bent, this happened in 474 contours, and in 522 with ROOT
- Changed `MnScan` and `MnParameterScan` return every point of a long scan, as ROOT does. They ended at 101 steps without a message, so `scan(0, 1000, -10.0, 10.0)` returned 102 points. It now returns 1,001 and takes as many calls. Scans of up to 101 steps are unchanged
- Changed The minimum Rust version is 1.88. It was 1.86
- Added Every public type implements `Debug`
- Changed Lints also deny fused and reordered arithmetic, and output from the library. Fit results are unchanged
- Changed `mise run check` compares fresh results with ROOT field by field. The comparison now also covers contour points, scan points and the calls of MINOS: 490 fields instead of 218
- Added five native astronomy fit examples: a gamma-ray spectrum, an exoplanet transit, a rotation curve, a supernova Hubble diagram, and a radial-velocity orbit. Each fits a licensed reduced table. Each writes reference values, fresh-seed Hesse errors, MINOS errors, and contour points. An independent script compares all five fits against iminuit.
- Added a web page that runs the five fits in the browser. Its engine, `minuit2-astro-engine`, exports `fit_case`, `profile_param`, `contour_pair` and `model_curve`. Christoph Deil (@cdeil) showed that the curve of 51 Peg b had too few points, and this is fixed, #64

## 0.7.2

- Fixed `MnHesse` and Migrad change a Hessian that is not positive definite as ROOT does. Their limit was 17 times higher than in ROOT. A fit with a correlation beyond about 0.999998 got errors that were far too small, for example 15.8 instead of 707. The fit was still valid. Fits with a smaller correlation are not affected. A covariance that ROOT accepts is no longer marked as forced
- Fixed Migrad stops where ROOT stops and reports why. In 12,000 random fits against ROOT 6.36.08, the validity or the reason differed in 2,392 and now differs in 379. A fit at its call limit keeps its errors and no longer counts as above the EDM limit. A tolerance near zero stops at the machine accuracy. A fit whose EDM is not a number is never valid. Call counts and last digits change
- Fixed The line search of Migrad takes ROOT's steps after a trial that does not improve, and fits its parabola as ROOT does. The first step of a parameter with one limit is held to half a unit, as with two limits
- Fixed Simplex takes ROOT's branches, stops at the machine accuracy for a tolerance near zero, and accepts a fit that converges on its last call. In the same random fits, 2,560 of 12,000 ended elsewhere or with another status, and now 149 do
- Fixed MINOS and `MnContours` start each refit from the errors and the covariance of the last one, as ROOT does. MINOS takes the same number of calls as ROOT in most fits. `MnContours` finds the four ends of a flat valley where it returned no points. A refit that ends far from its start is repeated without the covariance. On a curved valley, ROOT's single refit can land on the wrong side and report a valid error that is far too small, such as 0.196 where 1.949 is exact
- Fixed Every point that `MnContours` returns is on the contour level, within 2 percent of the error definition
- Fixed `MnScanMinimizer` reports the steps of the parameters as errors and no covariance, as ROOT does. Every error was the square root of twice the error definition
- Fixed A fit without free parameters is valid and takes one call
- Added `MnContours` traces a contour that a parameter limit cuts, as ROOT does. It has two points on the limit, and the contour follows the limit between them. Where two limits meet inside the contour, ROOT returns points below the level, and `MnContours` returns only points on it. Earlier releases returned no points. This replaces the empty contour of #59 by Christoph Deil (@cdeil), whose check that an end below the level is never a contour point stays
- Fixed A parameter released through `MnUserTransformation::parameter_mut` takes part in the transformation at once. It caused a panic in earlier releases
- Fixed `MinimumError::is_accurate` follows ROOT. It is false if HESSE or the matrix inversion failed, and for a covariance of Migrad that still changes by 10 percent or more. It was true in these cases. Fit results and validity do not change
- Fixed `MnHesse` reports a forced covariance at a point that is no minimum along one parameter, such as a saddle. ROOT reports the errors there as accurate, although HESSE has to make them up. The numbers are the same as in ROOT
- Fixed A result is never valid if an error of a free parameter, the covariance or the EDM is not a finite number. ROOT accepts a fit with an error that is not a number. `MnHesse` could also return one, after a fit that ran away. It now reports a failed inversion there, and the errors are the steps of the user. `MnMinimize` keeps a first Migrad result that converged if only an error is not a finite number, unless Simplex and the second Migrad give a valid result that is at most one percent of the error definition higher
- Added `ParameterError`, with `MnMinos::try_minos_error`, `MnContours::try_contour` and `MnScan::try_scan`. They name an unknown, fixed or repeated parameter instead of a panic or an invalid result
- Fixed An analytical gradient that does not cover every free parameter gives an invalid fit, at the start and in a later iteration. It caused a panic
- Fixed `MnContours` accepts any number of requested points. A very large number overflowed its call budget
- Fixed `MnContours` holds the ends of a contour at the parameter limits. Rounding could put an end just past a limit, and the contour was empty if the objective is undefined there
- Fixed `MnMinos` and `MnContours` refuse an invalid fit, as ROOT does. They could report valid errors and a contour for a fit that stopped before the minimum. `MinosError::is_valid` is now false for such a fit. `lower_error` and `upper_error` then return the parabolic error. The contour is empty. `MnMinos::find_cross_value` also refuses such a fit, and a fixed parameter. Check `FunctionMinimum::is_valid` first
- Changed Lints deny `unwrap`, `expect`, `panic!`, unchecked indexing and overflowing arithmetic in the library. Each exception states its reason. Fit results are unchanged
- Added The ROOT comparison covers contour points, on a weakly correlated quadratic and on a strongly correlated curved valley. The comparison script now returns exit status 1 if a workload fails
- Fixed MINOS finds the crossing on curved valleys. The last stage of its search could lose the crossing and return an invalid error, for example the lower error of `y` for the Rosenbrock function. It now keeps one trial on each side of the level, as in ROOT, and shares this search with `MnContours`
- Changed MINOS starts its refits as ROOT does: hidden parameters first move along the error ellipse, and each refit starts from the last one. Call counts change
- Fixed `MnContours` returns points on the contour for correlated parameters and for curved contours. Earlier releases put the four MINOS extremes at the fitted value of the other parameter. They searched for the other points along rays from the minimum and did not refit hidden parameters. At a correlation of -0.99, points sat at 50 times the requested level, and a curved contour could miss one side. Each extreme now has its refitted partner, and each further point comes from a search at right angles between two neighbours, as in ROOT. Points now start at the highest `par_x` and may be fewer than requested if a search fails
- Fixed `MnContours::contour` computes the MINOS errors once. It computed them twice. For a circle with four points, it takes as many calls as ROOT. Contours often take more calls than in ROOT and in earlier releases, because each point is refitted and checked. Reported by Christoph Deil (@cdeil), #64
- Changed `ContoursError::nfcn` returns the number of objective calls. It was always zero
- Fixed `MnHesse` returns ROOT's errors for parameters with limits. It used the slope of the limit transform alone, so errors were wrong near a limit and close to zero at one. MINOS starts from these errors, so its call counts can change for such parameters. The covariance is unchanged
- Changed The ROOT comparison of contours fails if a contour has the wrong number of points, an invalid MINOS side, a coordinate that is not finite, or a point off the contour level. Two equal but wrong contours passed before
- Changed The browser package also forbids unsafe code. `mise run check` first runs `scripts/check_rules.py`, which reports unsafe code, printing from library code and leftover file copies
- Fixed Converting a covariance to internal coordinates no longer drops the variance and correlations of a two-sided parameter just because its units are small. By Christoph Deil (@cdeil), #70
- Fixed MINOS profiling evaluates feasible coordinates and returns valid displacements for intervals capped by a parameter limit. Exhausted refits retain their call-limit flag. By Christoph Deil (@cdeil), #59
- Fixed The documentation names the right order for a Hessian from the user and for the data of `MnUserCovariance`: the lower triangle, row by row, so `[h00, h10, h11, h20, h21, h22]` for three parameters. It said "upper triangle". Check your matrix if you have three or more parameters. The code is unchanged

## 0.7.1

- Added A browser package, `minuit2-wasm`, with synchronous JavaScript cost functions, Migrad, Simplex, Minimize, Hesse, MINOS, contours and scans. Results are bit-identical to native Rust on the 15 reference workloads. It is built locally and is not published to npm
- Changed The crate forbids unsafe code, and CI runs cargo-mutants, cargo-fuzz and cargo-semver-checks. Mutation testing shards the library across eight jobs. These quality checks do not change runtime behavior
- Fixed The square-root transforms preserve small positive distances to one-sided limits. For example, Migrad now evaluates a start of `7.5e-13` at the supplied value for a lower limit of zero. By Christoph Deil (@cdeil), #58
- Fixed MINOS backs off toward the fitted minimum when its initial trials overshoot the target on a steep unbounded profile. By Christoph Deil (@cdeil), #60
- Fixed `MnContours::points` scales each refinement midpoint from its objective increase above the minimum. Earlier releases used the absolute objective value, so contour points moved off the contour when the objective had a constant offset. The scaling is exact for a quadratic objective only. Points now come back empty when a refinement midpoint lies below the fitted minimum. By Christoph Deil (@cdeil), #61

## 0.7.0

- Fixed Migrad and Hesse now include the second derivative of the bound transformation in analytical curvature, as ROOT does since 6.40.04. For parameters with limits this differs from the ROOT 6.36.08 reference, which lacks the term. A supplied Hessian at a parameter limit can now guide Migrad to an interior minimum. Covariances and call counts of fits with limits and analytical derivatives can change. By Christoph Deil (@cdeil), #53
- Changed `MnMigrad::minimize_grad` now rejects a function that declares `GradientParameterSpace::Internal`. It returns an invalid minimum with the starting values, an `fval` of `NaN` and zero calls. Earlier releases applied the bound transformation to such gradients twice, so fits with limits used wrong gradients. Supply derivatives in external coordinates, or call `MnMigrad::minimize` for numerical gradients. ROOT accepts internal gradients; this crate does not. By Christoph Deil (@cdeil), #54

## 0.6.1

- Added a CI job that builds the crate for WebAssembly (`wasm32-unknown-unknown`), and `mise run check`, which runs the main CI checks on one machine
- Fixed Numerical gradients apply the roundoff floor after the step-growth cap, as ROOT does. A floor above the cap no longer causes a panic. By Christoph Deil (@cdeil), #51
- Fixed The sine transform keeps doubly bounded starts near a limit at their supplied values whenever ROOT would use the inverse sine. Exactly bounded starts still move slightly inward for derivative evaluation. By Christoph Deil (@cdeil), #50
- Improved The documentation of `MnMinos::with_tolerance` now states its scope. Since 0.6.0 the value sets only the nuisance-parameter refits, at half the supplied value. The crossing search uses a fixed tolerance of 0.01, scaled by the error definition for objective-value comparisons. By Christoph Deil (@cdeil), #52

## 0.6.0

- Fixed With an analytical gradient but neither g2 nor a Hessian, Migrad now builds ROOT's numerical seed. Results and call counts change; the fixed-parameter quadratic takes 29 calls, as ROOT does, where it took 24
- Fixed The MINOS crossing search now uses ROOT's fixed tolerance of 0.01 and returns the first fit inside it. The lower and upper errors of `quadratic2_minos_p1` match ROOT
- Fixed Zero off-diagonal covariance entries from an analytical Hessian are now `+0.0`, as in ROOT, where they were `-0.0`
- Fixed Migrad with upper limits now ends where ROOT ends, at (1.3014331554, -2.0490160374) in 61 calls, where it took 43. The seed uses ROOT's signed step at negative curvature, and the sine transform keeps the sign of its derivative. The comparison covers three more limited workloads
- Fixed Simplex now reports ROOT's errors and no covariance, where it reported a unit-scale covariance. On the `quadratic2` Simplex fit, both errors were 1.414 and are now 0.447 and 0.402
- Fixed Numerical gradient steps now keep ROOT's curvature floor, and Hesse gradient refinement follows ROOT's steps and stopping rule. Call counts and some covariance digits change
- Fixed Hesse now uses a supplied analytical Hessian, changing covariance values and removing extra function calls from `nfcn()`. This needs two things: the saved gradient must be analytical, and the function must report both a gradient and a Hessian. A function that reports a Hessian without a gradient still uses finite differences
- Fixed Hesse marks the diagonal covariance returned at the call limit as invalid and not accurate
- Fixed `nfcn()` after Hesse and strategy-2 Migrad now reports the running total, including seed evaluations. Analytical Migrad also keeps the seed count for other strategies. Call-limit checks include that total and stop before iteration when the seed exhausts the budget, as ROOT does. Seed generation can still exceed the requested limit, as in ROOT. Numerical Hesse now evaluates the centre once, as ROOT does
- Fixed Migrad can leave a parameter limit when the line-search parabola has no minimum. On `quadratic2`, the former upper-limit result was 3.6775; the minimum is -0.69956
- Fixed Strategy 2 now computes the full inverse Hessian before its first step, including the analytical-gradient path
- Fixed The covariance update now sums one triangle, counting each off-diagonal element once
- Fixed The line search follows ROOT Minuit2 v6-36-08 when shortening trials, opening steps, bounding parabola vertices, and halving poor trials. Zero-coordinate step bounds, adaptive point spacing, and the shared twelve-trial counter also follow ROOT
- Fixed With tolerance 0.1, the Hahn1 fit from start 2 now stops where ROOT Minuit2 stops. Relative errors against certified values are 1.347e-2 for b1 and 1.678e-2 for b4. Releases before this change ended within 1e-2 of the certified values because their line search differed from ROOT's
- Fixed Analytical seeds use the Hessian diagonal when supplied, otherwise the function's finite g2. Without a Hessian, a supplied g2 that is short or not finite leaves the step-size estimate. After a negative-curvature step, a finite user g2 takes precedence over the Hessian diagonal. Limited parameters scale second derivatives by the squared transformation derivative
- Fixed Against released 0.5.5, the Rosenbrock strategy-1 run takes 140 calls, as ROOT does, where 0.5.5 took 152. The strategy-2 run takes 162 calls, as ROOT does, where 0.5.5 took 160
- Fixed The Rosenbrock function values now agree with ROOT Minuit2 v6-36-08: 3.459747538517e-05 against 3.459747567501e-05 for strategy 1, and 2.97582264946e-06 against 2.975822646186e-06 for strategy 2
- Fixed Maximum Rosenbrock covariance differences from ROOT are 1.8e-9 for strategy 1 and 1.1e-11 for strategy 2, down from 0.0981 and 0.0491 in 0.5.5
- Fixed Numerical results remain within their tolerances for all fifteen reference workloads, and no workload warns about call counts. Full parameters, errors, covariance, and smaller changes on the other workloads are recorded in [diff_summary.md](https://github.com/machine-made/minuit2-rs/blob/v0.6.0/reports/verification/diff_summary.md) and the files beside it
- Fixed The errors of parameters with limits now follow ROOT, which averages the two one-sided changes of the external value. The covariance was already equal to ROOT's. On the three limited `quadratic2` test fits, five of the six errors are smaller than before and one is larger
- Improved Every public item now has a doc comment. Compiling examples cover every public Rust type and algorithm entry point. Missing docs are denied
- Changed The parity report compares each output under an exact or a measured rule, each with a reason. Measured tolerances come from the spread between two builds of ROOT. For four `edm` fields, the rule checks each side against the stopping bound instead of comparing their difference
- Changed The minimum supported Rust version is 1.86, the oldest version that compiles the crate. Releases up to 0.5.5 did not build on 1.85 either
- Changed Machine precision now matches ROOT: `eps` is four times `f64::EPSILON`, and `eps2` is twice its square root. `MnMachinePrecision::compute_precision` returns the same precision as `new()`
- Changed `HessianGradientCalculator::compute` takes one `&FunctionGradient` in place of the separate `hessian_g2` and `hessian_gstep` vectors. Code that calls it must change
- Changed Migrad traces start with one seed record at `iter: 0`. Accepted iterations start at 1 and keep increasing across continuation passes. Analytical trace call counts add subsequent evaluations to the stored seed count, so they cannot jump backward. Analytical seed calls now also appear in the reported minimum count
- Changed The comparison report in `reports/compare/` is regenerated. Its Rosenbrock covariance error with a user gradient is now 0.0399, against 0.0382 for iminuit and 0.662 before the Hesse changes

## 0.5.5

- Changed The repository, homepage and docs links now point to github.com/machine-made/minuit2-rs. The code does not change
- Changed The crate is now published to crates.io with trusted publishing instead of a stored token
- Changed The benchmark and test tooling (criterion 0.7) and the build workflows use newer versions. The library code and its dependencies do not change

## 0.5.4

- Fixed The 0.5.3 README told readers to run `pip install minuit2`, but no `minuit2` package exists on PyPI, so the command would install whatever someone else registers under that name. The README now gives only the maturin build steps. The code does not change
- Removed `.github/workflows/wheels.yml` went. minuit2 has no PyPI release, and the Python package stays a build-from-source option with maturin

## 0.5.3

- Added `README.md` gained a Disclaimer section. It states that the software comes "as is", without warranty, and that it is not validated for engineering design, certification, or safety-critical use. This release puts it on the crates.io page
- Added `.github/workflows/wheels.yml` built the `minuit2` Python package (abi3, Python 3.9 and newer) for Linux, Windows, and macOS. Its PyPI upload never succeeded, and 0.5.4 removed the workflow: minuit2 is not on PyPI
- Fixed The optional `python` feature now uses `pyo3` 0.29 and `numpy` 0.29 (was 0.28). `pyo3` 0.28 had RUSTSEC-2026-0176 (out-of-bounds read in `nth` and `nth_back` for `PyList` and `PyTuple` iterators) and RUSTSEC-2026-0177 (missing `Sync` bound on `PyCFunction::new_closure` closures). The Python tests pass on a wheel built with 0.29
- Fixed `Cargo.lock` now pins `crossbeam-epoch` 0.9.21 (was 0.9.18) for RUSTSEC-2026-0204, reached through the optional `rayon` feature, and `anyhow` 1.0.104 (was 1.0.102) for RUSTSEC-2026-0190, a development dependency only. The `Security audit` and `cargo-deny` CI jobs pass again
- Improved The README now reports measured wall-clock results against C++ Minuit2 instead of "not benchmarked": Rust is faster on USGS EQ (0.79x) and CERN dimuon (0.78x), and slower on NOAA CO2 (1.6x) and NIST StRD (2.6x), with runs pinned to one core. `examples/comparison.png` and the CERN dimuon fits were regenerated against v0.5.2
- Improved The README verification section now matches v0.5.2: the differential suite gives 12 pass, 0 warn, 0 fail. Lanczos3 and MGH09 remain the out-of-the-box failures, shared with C++ Minuit2
- Improved The README banner now loads from an absolute URL, so it also shows on crates.io
- Changed The project entered maintenance mode. The README states that the crate is feature-complete. Dependabot now opens security updates only; the `cargo-audit` and `cargo-deny` CI gates stay

## 0.5.2

- Fixed Migrad now performs ROOT's Hesse-verified convergence check (strategy ≥ 2, or strategy 1 with `dcovar > 0.05`) and continues minimization from the Hesse state with an enlarged call budget when Hesse raises EDM above tolerance, mirroring `VariableMetricBuilder.cxx`. The NIST Hahn1 dataset now reaches the certified solution from the standard starting values with plain strategy-1 Migrad — previously it returned `valid=False` (`above_max_edm`). Includes MnHesse parity fixes (cross-term `yy` caching, sag-failure failed state), a NaN/negative-EDM guard in the inner loop, and correct call-limit reporting for fits that converge inside the extended verification budget.

## 0.5.1

- Added NIST StRD certified-oracle tests: 8 datasets (Misra1a/b, Chwirut2, Rat42, Kirby2, Thurber, Gauss1, ENSO) fit to the NIST-certified parameter values
- Added Property-based metamorphic tests (`proptest`): translation, scaling, permutation, and start-point invariances over randomized inputs
- Added Expanded the `iminuit` differential drop-in harness from 20 to 27 checks
- Added README: an honest "Pure Rust vs C++ Minuit2" comparison (head-to-head function-evaluation counts from the ROOT harness) and a Testing section
- Fixed macOS CI: `cargo test --all-features` now links correctly when the pyo3 `extension-module` + `abi3` features are enabled (added `-undefined dynamic_lookup` via `.cargo/config.toml`). Dev/CI only; the published library is unaffected
- Improved Reduced allocation churn in the hot minimizer paths, with **bit-identical** numerical results (NFCN, fval, parameters, and covariance unchanged — verified by byte-identical regeneration of the ROOT differential outputs): `Numerical2PGradientCalculator` reuses two scratch vectors across the 2-point central-difference loop instead of cloning the parameter vector on every function evaluation. `mn_linesearch` reuses one scratch vector (`copy_from` + `axpy`) instead of allocating on each of its up-to-14 step evaluations. These source-level changes benefit all downstream builds. Criterion on this crate's bench suite shows ~13–29% wall-clock improvement (Rosenbrock Migrad -15%, Migrad+Hesse -16%, Minos -16%, Scan serial -29%)
- Improved Enabled `lto = true` + `codegen-units = 1` for this crate's own `release` builds (benches/examples). No effect on numerical output

## 0.5.0

- Added Python packaging: `pyproject.toml` (maturin backend, mixed layout under `python/`), `cdylib` crate-type, and an abi3 wheel. The bindings are now installable/importable (`from minuit2 import Minuit`)
- Added measured iminuit-compatible Python API subset (phase 1): method chaining (`migrad`/`hesse`/`simplex`/`minos` return `self`); `minos` populates `merrors`; new `errordef`/`strategy`/`tol` (read/write) and `fmin`/`params`/`merrors`/`nfcn`/`npar`/`nfit`/`parameters`/`accurate` properties; new `FMin`/`Param`/`MError` classes
- Added measured iminuit-compatible scan subset (phase 2): `mnprofile` (re-minimized 1D profile), `contour` (fixed-others value grid). Scan/profile/contour methods return numpy arrays
- Fixed Migrad: a free parameter started *exactly* on a limit no longer gets stuck on the bound. The bound transform's zero Jacobian at the boundary produced a zero seed gradient (EDM=0) and a premature "converged" result; the seed now performs a negative-curvature escape (`escape_negative_curvature` in `src/migrad/seed.rs`) when `g2 <= 0`, matching ROOT/iminuit. Off-boundary fits are unchanged. Regression test: `tests/limit_boundary.rs`
- Fixed all generated-CSV writers (`generate_parity_report.py`, `compare_ref_vs_rust.py`, `generate_similarity_audit.py`) to emit `LF` line terminators instead of the `csv` module's default `CRLF`, which had tripped `git diff --check`
- Changed Renamed `Minuit.contour(par_x, par_y, npoints)` -> `Minuit.mncontour(x, y, *, cl=None, size=100)` (Minos contour boundary points, returned as a closed `(size+1, 2)` numpy array). `cl` scaling is not yet implemented
- Changed Renamed `Minuit.scan(param, nsteps, low, high)` -> `Minuit.profile(vname, *, size=100, bound=2.0, subtract_min=False)` (1D profile with other params held fixed, returns `(x, fvals)` numpy arrays)
- Changed `Minuit.scan(...)` now refers to iminuit's brute-force global minimizer and currently raises `NotImplementedError` (deferred), rather than silently doing a 1D profile under the old name
- Changed Slimmed the published crate from 8.4 MiB (237 files) to ~97 KiB by switching `Cargo.toml` from an `exclude` blocklist to an anchored `include` allowlist. The crate now ships only the library/example/bench source, `README`, `CHANGELOG`, and the two license files; example datasets, verification reports, coverage dumps, figures, and dev tooling are no longer published
- Changed Licensed the crate as `LGPL-2.1-or-later`, matching the upstream ROOT Minuit2 that it reimplements. (Earlier 0.5.0 development drafts had used `MIT OR Apache-2.0`; since this is a reimplementation of LGPL code rather than a clean-room work, the honest and safe license is the upstream one. No permissively-licensed version was ever published.) Added the `LGPL-2.1` text as `LICENSE` and a `NOTICE` crediting the original CERN/PH-SFT authors
- Changed Clarified public provenance wording: this crate is an independent Rust reimplementation validated against ROOT Minuit2 as a numerical reference; ROOT Minuit2 is not a source dependency. Removed loose "clean-room" phrasing
- Changed Updated the release workflow gate to require release tags to be reachable from `origin/main` and to run `cargo package --locked` before `cargo publish --locked`
- Changed Retargeted the scheduled scientific-demo artifact commit gate from `master` to `main`

## 0.4.2

- Added a `cargo-deny` CI gate alongside the existing `cargo-audit` check. `deny.toml` enforces a permissive license allowlist, denies unknown registries and git sources, and gates the advisory database against the entire dependency graph
- Added `examples/data/SHA256SUMS` pinning the SHA-256 of every scientific reference data file to the blob tracked in git
- Fixed Upgraded `pyo3` 0.28.0 → 0.28.3. The 0.28.0 lockfile entry was yanked on crates.io and carried RUSTSEC-2026-0013 (type confusion in `#[pyclass(extends=<native>)]` with the `abi3` feature on Python 3.12+). The Python bindings in this crate do not use `extends=`, so the library was not materially exposed, but the yanked version was replaced anyway
- Fixed Hardened all four GitHub Actions workflows against shell injection: every `${{ inputs.* }}` and `${{ github.event.inputs.* }}` used in a `run:` block is now routed through a step-level `env:` map so user input lands in bash as data, never as program source. Numeric inputs are validated at the top of the step
- Fixed Hardened the release workflow against awk code injection through a maliciously-named tag. `VERSION` is now passed to awk via `-v` (data binding) and matched with `index()` (literal prefix), not spliced into the awk program
- Fixed Pinned every third-party GitHub Action by commit SHA across `ci.yml`, `release.yml`, `scientific-demo.yml`, and `scientific-demo-scheduled.yml` (8 distinct actions). Floating refs like `@v4` and `@stable` can be force-moved upstream; SHA pins close that supply-chain vector
- Fixed Split scientific-demo workflows so the benchmark job runs with `permissions: contents: read`. Only the follow-up `commit-refresh` / `commit-artifacts` job carries `contents: write`, and only when gated on `master` (scheduled) or the `auto_commit` input (manual)
- Fixed Release job now rejects any tag whose commit is not an ancestor of `origin/master`: a release cannot ship from an unreviewed branch
- Changed Security hardening and supply-chain release. No runtime API or behavior changes; the Rust library surface is identical to 0.4.1
- Changed Rewrote `scripts/fetch_scientific_demo_data.sh` to verify content against the manifest, stage downloads to a sibling tempfile, and only move into place after a successful checksum match. Restored TLS verification on every download (no more `curl -k`); `--proto '=https'` refuses any non-HTTPS scheme including on redirects. Any mismatch or missing manifest entry aborts with a clear diagnostic
- Changed Refreshed the NOAA CO₂ reference snapshot to the current upstream (additive February 2026 row and small retroactive uncertainty revisions, consistent with NOAA post-analysis practice)
- Removed Miri CI job (nightly toolchain incompatibility with `quote` crate build script)

## 0.4.1

- Added ROOT v6-36-08 verification harness with parity baseline for cross-validation
- Added Executed-surface gate with expanded verification workloads
- Added Scientific demonstration examples (Rosenbrock, Himmelbayas, Rastrigin, sphere functions)
- Added Fair solver benchmark workflow with automated artifact refresh
- Added scheduled scientific benchmark workflow with auto-commit to master
- Added verification snapshot and developer guide sections
- Fixed Security: upgraded PyO3 0.23 → 0.28 to resolve RUSTSEC-2025-0020
- Fixed Resolved all clippy warnings for clean CI lint gate
- Fixed Corrected two API errors in README examples
- Fixed Applied cargo fmt across entire codebase
- Improved `MnScan`, `MnContours`, and `MnMinos` internal implementations
- Improved Expanded README with comprehensive user guide integrating DOC.md content
- Changed Internal refactoring: tightened executed-surface mapping and reduced false positives
- Changed Enhanced `MnMinimize` internal logic and state handling
- Changed Expanded test coverage (93 tests, up from 92)
- Changed Finalized examples cleanup for cleaner CI workflow
- Removed main branch alias, targeting master only

## 0.4.0

- Added Analytical gradient support via `AnalyticalGradientCalculator` trait — users can provide exact gradients for faster convergence
- Added Parallel parameter scans with rayon (opt-in via `parallel` feature) — simultaneous evaluation across scan ranges
- Added Python bindings via PyO3 (opt-in via `python` feature) — call minuit2 minimizers from Python
- Added `MnMinimize` combined minimizer — automatic Simplex → Migrad fallback strategy
- Added Criterion benchmarks for performance regression tracking
- Added Robustness test suite — NaN/Inf resilience, boundary edge cases, high-dimensional stress tests
- Added error analysis examples
- Improved Streamlined README and DOC.md for v0.4.0 features
- Improved CHANGELOG.md now used for GitHub release notes
- Changed Enhanced panic safety in core minimizers with comprehensive edge-case handling
- Changed CI/CD improvements: security audit, code coverage, benchmark jobs

## 0.3.0

- Added `MnHesse` — Full Hessian computation for accurate parameter errors and covariance
- Added `MnMinos` — Profile-likelihood asymmetric confidence intervals
- Added `MnScan` — 1D parameter scans with minimum tracking
- Added `MnContours` — 2D confidence contour computation
- Added Global correlation coefficients and covariance squeeze utilities
- Added 76 tests (48 unit + 8 Migrad + 6 Simplex + 4 Hesse + 3 Minos + 3 Scan + 2 Contours + 2 doctests)

## 0.2.0

- Added `MnMigrad` — quasi-Newton minimizer with DFP/BFGS inverse Hessian update
- Added Quadratic interpolation (`MnParabola`, `MnParabolaPoint`)
- Added Parabolic line search (`mn_linesearch`)
- Added Positive-definite matrix correction (`make_pos_def`)
- Added Two-point central difference gradient (`Numerical2PGradientCalculator`)
- Added Full Migrad implementation: seed, builder, minimizer, public API
- Added 58 tests (42 unit + 8 Migrad + 6 Simplex + 2 doctests)

## 0.1.0

- Added `FCN` trait with blanket impl for closures
- Added Parameter management: free, bounded, fixed, constant
- Added Sin/sqrt parameter transforms for bounded optimization
- Added `MnSimplex` minimizer (Minuit variant of Nelder-Mead)
- Added `FunctionMinimum` result type with Display impl
- Added `MnStrategy` (low/medium/high optimization presets)
- Added `nalgebra` for all linear algebra
