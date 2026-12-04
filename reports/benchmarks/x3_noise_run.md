# Benchmark noise validation

Date: 2026-12-04 (UTC). CPU: Intel(R) Xeon(R) CPU E5-2620 v3 @ 2.40GHz.
Compiler: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`.
Base and head: `aa41abad0c6fe822de7d84b4ff1723f305ad76dc`.

The consecutive noise gate passed in retry runs 1 and 2 below (both exit 0).
The earlier pair remains recorded, including its INVALID result.
The slowdown positive control passed: the script rejected the doubled work with exit 1.
`cargo test --locked --all-features` passed on both the measured revision and
the delivery base `e5574df` (exit 0; 313 passed, one ignored).

Each run discards one warm-up round and measures three base/head/control rounds,
using default Criterion timings for default and parallel features. There are 23 listed ids.
Times are mean median estimates in nanoseconds. Ratio and control are means of
per-round head/base and control/base ratios. Spread is max/min minus one across
the six measured baseline passes. A spread above 0.05 marks a row unstable;
its threshold is max(1.10, 1 + spread). Control drift must remain at most 0.05.
Runs hold the host heavy-job lock with two build jobs and two Rayon threads.

## Run 1

`RESULT: OK rows=23 max_ratio=1.022 control_max_drift=0.037`

| Features | Benchmark | Base ns | Head ns | Control ns | Ratio | Control | Spread | Threshold | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| default | Rosenbrock 2D: MnMigrad minimize | 26249.3 | 26703.0 | 26405.7 | 1.0174 | 1.0060 | 0.0170 | 1.1000 | stable |
| default | Rosenbrock 2D: MnMinimize hybrid | 28554.0 | 28688.9 | 28705.9 | 1.0048 | 1.0054 | 0.0162 | 1.1000 | stable |
| default | Rosenbrock 2D: MnSimplex minimize | 3783.4 | 3844.3 | 3758.0 | 1.0163 | 0.9934 | 0.0304 | 1.1000 | stable |
| default | Quadratic 4D: MnMigrad minimize | 8315.9 | 8449.2 | 8432.9 | 1.0160 | 1.0141 | 0.0227 | 1.1000 | stable |
| default | Quadratic 2D: MnMigrad + MnHesse | 9226.0 | 9275.9 | 9561.4 | 1.0058 | 1.0367 | 0.0824 | 1.1000 | unstable |
| default | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23485.2 | 23808.1 | 24192.6 | 1.0137 | 1.0302 | 0.0662 | 1.1000 | unstable |
| default | Quadratic 2D: MnMinos error(0) | 23086.3 | 23386.5 | 22869.6 | 1.0130 | 0.9910 | 0.0372 | 1.1000 | stable |
| default | Correlated 2D: MnContours 12 points | 49388.8 | 49628.8 | 50266.9 | 1.0055 | 1.0180 | 0.0617 | 1.1000 | unstable |
| default | Quadratic 2D: MnScan serial (101 points) | 689.0 | 683.8 | 696.5 | 0.9927 | 1.0110 | 0.0428 | 1.1000 | stable |
| default | Kernel: make_pos_def 20x20 | 32477.7 | 32309.9 | 32302.6 | 0.9950 | 0.9949 | 0.0307 | 1.1000 | stable |
| default | Kernel: line search 1D quadratic | 125.6 | 123.2 | 126.5 | 0.9807 | 1.0077 | 0.0355 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMigrad minimize | 26586.1 | 27106.6 | 26229.7 | 1.0197 | 0.9867 | 0.0336 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMinimize hybrid | 28972.0 | 28925.4 | 28869.4 | 0.9985 | 0.9965 | 0.0174 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnSimplex minimize | 3844.0 | 3724.0 | 3729.5 | 0.9704 | 0.9723 | 0.1056 | 1.1056 | unstable |
| parallel | Quadratic 4D: MnMigrad minimize | 8393.5 | 8411.0 | 8595.3 | 1.0023 | 1.0241 | 0.0560 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnMigrad + MnHesse | 9386.8 | 9597.0 | 9263.1 | 1.0224 | 0.9868 | 0.0286 | 1.1000 | stable |
| parallel | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23839.6 | 24102.5 | 23903.1 | 1.0112 | 1.0028 | 0.0479 | 1.1000 | stable |
| parallel | Quadratic 2D: MnMinos error(0) | 22719.1 | 22809.6 | 22764.4 | 1.0041 | 1.0020 | 0.0159 | 1.1000 | stable |
| parallel | Correlated 2D: MnContours 12 points | 49587.1 | 49162.7 | 49216.2 | 0.9916 | 0.9928 | 0.0328 | 1.1000 | stable |
| parallel | Quadratic 2D: MnScan serial (101 points) | 720.7 | 708.9 | 709.6 | 0.9849 | 0.9860 | 0.0786 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnScan parallel (101 points) | 9426.0 | 9576.8 | 9405.4 | 1.0186 | 0.9992 | 0.1350 | 1.1350 | unstable |
| parallel | Kernel: make_pos_def 20x20 | 32462.3 | 32468.9 | 32672.7 | 1.0002 | 1.0065 | 0.0232 | 1.1000 | stable |
| parallel | Kernel: line search 1D quadratic | 123.5 | 123.4 | 124.4 | 0.9997 | 1.0073 | 0.0202 | 1.1000 | stable |

## Run 2

`RESULT: INVALID rows=23 max_ratio=1.023 control_max_drift=0.064`

| Features | Benchmark | Base ns | Head ns | Control ns | Ratio | Control | Spread | Threshold | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| default | Rosenbrock 2D: MnMigrad minimize | 26225.7 | 26818.2 | 26851.1 | 1.0226 | 1.0240 | 0.0461 | 1.1000 | stable |
| default | Rosenbrock 2D: MnMinimize hybrid | 28688.5 | 28662.0 | 29041.3 | 0.9991 | 1.0123 | 0.0182 | 1.1000 | stable |
| default | Rosenbrock 2D: MnSimplex minimize | 3745.6 | 3756.7 | 3755.2 | 1.0030 | 1.0026 | 0.0193 | 1.1000 | stable |
| default | Quadratic 4D: MnMigrad minimize | 8489.1 | 8348.5 | 8689.4 | 0.9838 | 1.0235 | 0.1151 | 1.1151 | unstable |
| default | Quadratic 2D: MnMigrad + MnHesse | 9388.3 | 9474.1 | 9245.4 | 1.0094 | 0.9851 | 0.0578 | 1.1000 | unstable |
| default | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23813.8 | 23437.8 | 23193.4 | 0.9844 | 0.9744 | 0.0537 | 1.1000 | unstable |
| default | Quadratic 2D: MnMinos error(0) | 22633.3 | 23108.6 | 22875.3 | 1.0210 | 1.0108 | 0.0308 | 1.1000 | stable |
| default | Correlated 2D: MnContours 12 points | 49413.8 | 49258.3 | 49660.7 | 0.9969 | 1.0053 | 0.0319 | 1.1000 | stable |
| default | Quadratic 2D: MnScan serial (101 points) | 699.3 | 710.2 | 698.1 | 1.0156 | 0.9984 | 0.0347 | 1.1000 | stable |
| default | Kernel: make_pos_def 20x20 | 32616.8 | 32236.4 | 32612.1 | 0.9887 | 1.0004 | 0.0407 | 1.1000 | stable |
| default | Kernel: line search 1D quadratic | 126.0 | 123.7 | 123.9 | 0.9823 | 0.9835 | 0.0600 | 1.1000 | unstable |
| parallel | Rosenbrock 2D: MnMigrad minimize | 26272.0 | 26826.8 | 27048.4 | 1.0211 | 1.0296 | 0.0468 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMinimize hybrid | 28689.9 | 28665.9 | 28685.4 | 0.9992 | 0.9999 | 0.0181 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnSimplex minimize | 3825.9 | 3816.5 | 3805.2 | 1.0000 | 0.9969 | 0.0953 | 1.1000 | unstable |
| parallel | Quadratic 4D: MnMigrad minimize | 8351.3 | 8478.2 | 8579.3 | 1.0152 | 1.0273 | 0.0706 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnMigrad + MnHesse | 9557.0 | 9504.5 | 9477.8 | 0.9947 | 0.9918 | 0.0264 | 1.1000 | stable |
| parallel | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 24286.8 | 23854.6 | 23561.9 | 0.9824 | 0.9706 | 0.0722 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnMinos error(0) | 22885.4 | 22745.4 | 22897.5 | 0.9939 | 1.0005 | 0.0183 | 1.1000 | stable |
| parallel | Correlated 2D: MnContours 12 points | 49174.4 | 49902.3 | 49043.3 | 1.0149 | 0.9974 | 0.0374 | 1.1000 | stable |
| parallel | Quadratic 2D: MnScan serial (101 points) | 714.3 | 711.6 | 726.6 | 0.9967 | 1.0168 | 0.0947 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnScan parallel (101 points) | 9473.4 | 9045.9 | 8862.8 | 0.9556 | 0.9359 | 0.1189 | 1.1189 | unstable |
| parallel | Kernel: make_pos_def 20x20 | 32621.9 | 32785.6 | 32472.7 | 1.0051 | 0.9955 | 0.0175 | 1.1000 | stable |
| parallel | Kernel: line search 1D quadratic | 123.3 | 124.0 | 123.6 | 1.0055 | 1.0024 | 0.0068 | 1.1000 | stable |

The second run is invalid because the parallel scan control drift is 0.064.
No tolerance was changed in response to this result.
The earlier pre-fix run passed (23 rows, maximum ratio 1.032, control drift 0.045);
its immediate successor stopped before measuring because the lock was unavailable.
The script now releases the lock explicitly and prevents cargo from inheriting its descriptor.

## Retry run 1

`RESULT: OK rows=23 max_ratio=1.021 control_max_drift=0.035`

Started 2026-12-04 at 14:01:49 UTC. Exit code: 0.

| Features | Benchmark | Base ns | Head ns | Control ns | Ratio | Control | Spread | Threshold | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| default | Rosenbrock 2D: MnMigrad minimize | 26749.9 | 26662.4 | 26502.2 | 0.9968 | 0.9909 | 0.0353 | 1.1000 | stable |
| default | Rosenbrock 2D: MnMinimize hybrid | 29021.1 | 29116.6 | 28805.3 | 1.0033 | 0.9926 | 0.0125 | 1.1000 | stable |
| default | Rosenbrock 2D: MnSimplex minimize | 3743.6 | 3750.0 | 3834.7 | 1.0017 | 1.0243 | 0.0496 | 1.1000 | stable |
| default | Quadratic 4D: MnMigrad minimize | 8448.4 | 8292.1 | 8331.6 | 0.9819 | 0.9865 | 0.0556 | 1.1000 | unstable |
| default | Quadratic 2D: MnMigrad + MnHesse | 9479.0 | 9425.4 | 9323.6 | 0.9943 | 0.9833 | 0.0901 | 1.1000 | unstable |
| default | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23372.2 | 23863.2 | 23556.7 | 1.0210 | 1.0079 | 0.0346 | 1.1000 | stable |
| default | Quadratic 2D: MnMinos error(0) | 22894.4 | 22980.7 | 22911.5 | 1.0038 | 1.0007 | 0.0300 | 1.1000 | stable |
| default | Correlated 2D: MnContours 12 points | 49265.0 | 49534.1 | 49135.1 | 1.0055 | 0.9974 | 0.0192 | 1.1000 | stable |
| default | Quadratic 2D: MnScan serial (101 points) | 698.9 | 698.2 | 682.7 | 0.9994 | 0.9771 | 0.0383 | 1.1000 | stable |
| default | Kernel: make_pos_def 20x20 | 32267.9 | 32596.5 | 32257.4 | 1.0101 | 0.9997 | 0.0093 | 1.1000 | stable |
| default | Kernel: line search 1D quadratic | 124.4 | 124.3 | 123.8 | 0.9991 | 0.9950 | 0.0154 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMigrad minimize | 26617.7 | 26421.5 | 26464.3 | 0.9928 | 0.9946 | 0.0373 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMinimize hybrid | 28931.1 | 28633.4 | 28624.1 | 0.9897 | 0.9894 | 0.0318 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnSimplex minimize | 3857.3 | 3774.7 | 3721.2 | 0.9788 | 0.9648 | 0.0559 | 1.1000 | unstable |
| parallel | Quadratic 4D: MnMigrad minimize | 8509.5 | 8387.2 | 8513.0 | 0.9857 | 1.0007 | 0.0594 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnMigrad + MnHesse | 9412.4 | 9428.9 | 9500.2 | 1.0022 | 1.0096 | 0.0328 | 1.1000 | stable |
| parallel | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23712.1 | 24078.3 | 23672.5 | 1.0156 | 0.9984 | 0.0238 | 1.1000 | stable |
| parallel | Quadratic 2D: MnMinos error(0) | 22889.6 | 22931.6 | 22685.9 | 1.0019 | 0.9912 | 0.0291 | 1.1000 | stable |
| parallel | Correlated 2D: MnContours 12 points | 50761.9 | 49600.5 | 49098.3 | 0.9773 | 0.9674 | 0.0646 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnScan serial (101 points) | 720.5 | 712.8 | 713.6 | 0.9898 | 0.9909 | 0.0748 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnScan parallel (101 points) | 9309.9 | 9300.7 | 9285.7 | 0.9976 | 0.9979 | 0.1648 | 1.1648 | unstable |
| parallel | Kernel: make_pos_def 20x20 | 32371.8 | 32379.8 | 32426.8 | 1.0003 | 1.0017 | 0.0093 | 1.1000 | stable |
| parallel | Kernel: line search 1D quadratic | 124.9 | 124.9 | 123.6 | 0.9998 | 0.9901 | 0.0356 | 1.1000 | stable |

## Retry run 2

`RESULT: OK rows=23 max_ratio=1.054 control_max_drift=0.029`

Started 2026-12-04 at 15:05:51 UTC. Exit code: 0.

| Features | Benchmark | Base ns | Head ns | Control ns | Ratio | Control | Spread | Threshold | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| default | Rosenbrock 2D: MnMigrad minimize | 27153.7 | 26524.7 | 26504.5 | 0.9768 | 0.9761 | 0.0360 | 1.1000 | stable |
| default | Rosenbrock 2D: MnMinimize hybrid | 28958.2 | 28887.4 | 28705.3 | 0.9976 | 0.9912 | 0.0264 | 1.1000 | stable |
| default | Rosenbrock 2D: MnSimplex minimize | 3778.7 | 3804.2 | 3844.8 | 1.0068 | 1.0173 | 0.0765 | 1.1000 | unstable |
| default | Quadratic 4D: MnMigrad minimize | 8404.4 | 8857.9 | 8367.5 | 1.0539 | 0.9956 | 0.0139 | 1.1000 | stable |
| default | Quadratic 2D: MnMigrad + MnHesse | 9340.5 | 9457.4 | 9396.4 | 1.0126 | 1.0060 | 0.0345 | 1.1000 | stable |
| default | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23247.0 | 24071.3 | 23832.8 | 1.0352 | 1.0254 | 0.0456 | 1.1000 | stable |
| default | Quadratic 2D: MnMinos error(0) | 22876.1 | 22990.6 | 22985.2 | 1.0053 | 1.0049 | 0.0351 | 1.1000 | stable |
| default | Correlated 2D: MnContours 12 points | 49828.3 | 49556.3 | 49527.8 | 0.9950 | 0.9944 | 0.0596 | 1.1000 | unstable |
| default | Quadratic 2D: MnScan serial (101 points) | 688.5 | 684.1 | 684.1 | 0.9937 | 0.9937 | 0.0151 | 1.1000 | stable |
| default | Kernel: make_pos_def 20x20 | 32469.7 | 32596.9 | 32271.5 | 1.0042 | 0.9940 | 0.0281 | 1.1000 | stable |
| default | Kernel: line search 1D quadratic | 123.6 | 123.9 | 123.6 | 1.0022 | 1.0000 | 0.0079 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMigrad minimize | 26833.7 | 26341.6 | 26957.5 | 0.9820 | 1.0051 | 0.0421 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnMinimize hybrid | 28810.4 | 28697.4 | 28800.1 | 0.9962 | 0.9999 | 0.0295 | 1.1000 | stable |
| parallel | Rosenbrock 2D: MnSimplex minimize | 3744.8 | 3772.2 | 3746.4 | 1.0074 | 1.0005 | 0.0208 | 1.1000 | stable |
| parallel | Quadratic 4D: MnMigrad minimize | 8378.0 | 8416.5 | 8435.6 | 1.0046 | 1.0068 | 0.0365 | 1.1000 | stable |
| parallel | Quadratic 2D: MnMigrad + MnHesse | 9575.5 | 9384.8 | 9299.8 | 0.9802 | 0.9712 | 0.0612 | 1.1000 | unstable |
| parallel | Gaussian fit (chi-square, 3 params): Migrad + Hesse | 23766.0 | 23640.1 | 23567.4 | 0.9947 | 0.9917 | 0.0261 | 1.1000 | stable |
| parallel | Quadratic 2D: MnMinos error(0) | 22597.6 | 23043.4 | 22656.3 | 1.0197 | 1.0026 | 0.0090 | 1.1000 | stable |
| parallel | Correlated 2D: MnContours 12 points | 50013.5 | 49652.3 | 49616.6 | 0.9940 | 0.9936 | 0.0882 | 1.1000 | unstable |
| parallel | Quadratic 2D: MnScan serial (101 points) | 711.7 | 703.5 | 714.7 | 0.9887 | 1.0047 | 0.0472 | 1.1000 | stable |
| parallel | Quadratic 2D: MnScan parallel (101 points) | 9489.0 | 9184.0 | 9467.1 | 0.9689 | 0.9988 | 0.1045 | 1.1045 | unstable |
| parallel | Kernel: make_pos_def 20x20 | 32352.4 | 32627.9 | 32366.1 | 1.0085 | 1.0004 | 0.0042 | 1.1000 | stable |
| parallel | Kernel: line search 1D quadratic | 124.0 | 123.7 | 123.3 | 0.9974 | 0.9940 | 0.0095 | 1.1000 | stable |

## Slowdown positive control

In a separate throwaway clone, `make_pos_def` called the original implementation
twice. `std::hint::black_box` retained the first result so the optimizer could not
remove the extra work. The returned result was unchanged. No mutation was made
to the production source tree.

| Features | Benchmark | Base ns | Head ns | Control ns | Ratio | Control |
|---|---|---:|---:|---:|---:|---:|
| default | Kernel: make_pos_def 20x20 | 32313.3 | 64614.1 | 32298.4 | 2.000 | 1.000 |
| parallel | Kernel: make_pos_def 20x20 | 32725.8 | 65298.6 | 32458.4 | 1.996 | 0.992 |

```text
RESULT: FAIL rows=23 max_ratio=2.000 control_max_drift=0.037 slowest="Kernel: make_pos_def 20x20" (default features) failing=Kernel: make_pos_def 20x20 (default), Kernel: make_pos_def 20x20 (parallel)
```

Exit code: 1, as required. The control drift remained below 0.05.

The timing evidence above uses the fixed revision stated at the top. Main later
advanced to `e5574df`; the delivery branch includes that MINOS correction.
These measurements validate the comparison script, not a performance comparison
between those two main revisions.
