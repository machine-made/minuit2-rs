| Problem | n | Mode | Side | nfcn | ngrad | wall ms min/median/max | IQR ms | Δparams | Δcov |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| rosenbrock | 2 | numeric | cpp | 166 | 0 | 0.056/0.058/0.084 | 0.005 | 0 | 0.0 |
| rosenbrock | 2 | numeric | rust | 166 | 0 | 0.021/0.022/0.047 | 0.001 | 2.58e-11 | 9.740775801309193e-09 |
| rosenbrock | 2 | analytic | cpp | 90 | 19 | 0.054/0.058/0.115 | 0.006 | 0 | 0.0 |
| rosenbrock | 2 | analytic | rust | 90 | 19 | 0.020/0.021/0.037 | 0.001 | 7.57e-14 | 2.2929214839870475e-12 |
| rosenbrock | 5 | numeric | cpp | 455 | 0 | 0.105/0.113/0.182 | 0.015 | 0 | 0.0 |
| rosenbrock | 5 | numeric | rust | 455 | 0 | 0.040/0.043/0.057 | 0.004 | 3.02e-05 | 0.002871889766811873 |
| rosenbrock | 5 | analytic | cpp | 162 | 31 | 0.084/0.090/0.155 | 0.017 | 0 | 0.0 |
| rosenbrock | 5 | analytic | rust | 162 | 31 | 0.035/0.038/0.077 | 0.003 | 1.55e-08 | 6.284155089805627e-07 |
| rosenbrock | 10 | numeric | cpp | 1408 | 0 | 0.329/0.339/0.471 | 0.029 | 0 | 0.0 |
| rosenbrock | 10 | numeric | rust | 1428 | 0 | 0.111/0.115/0.165 | 0.006 | 0.00396 | 0.039492940010459436 |
| rosenbrock | 10 | analytic | cpp | 320 | 55 | 0.167/0.177/0.319 | 0.022 | 0 | 0.0 |
| rosenbrock | 10 | analytic | rust | 320 | 55 | 0.080/0.092/0.193 | 0.010 | 6.75e-10 | 1.9599037774754326e-08 |
| rosenbrock | 20 | numeric | cpp | 4201 | 0 | 1.509/1.559/2.209 | 0.076 | 0 | n/a |
| rosenbrock | 20 | numeric | rust | 4235 | 0 | 0.422/0.446/0.478 | 0.022 | 0.00315 | n/a |
| rosenbrock | 20 | analytic | cpp | 689 | 97 | 0.516/0.534/0.690 | 0.021 | 0 | 0.0 |
| rosenbrock | 20 | analytic | rust | 695 | 97 | 0.287/0.292/0.359 | 0.021 | 0.0045 | 0.17822874207425202 |
| rosenbrock | 50 | numeric | cpp | 17776 | 0 | 13.956/14.408/15.883 | 0.649 | 0 | 0.0 |
| rosenbrock | 50 | numeric | rust | 17766 | 0 | 3.649/3.883/4.796 | 0.200 | 0.0886 | n/a |
| rosenbrock | 50 | analytic | cpp | 2426 | 221 | 3.865/4.073/5.446 | 0.335 | 0 | 0.0 |
| rosenbrock | 50 | analytic | rust | 2433 | 223 | 2.757/2.925/3.524 | 0.144 | 0.000956 | 0.2973730417717349 |
| quadratic | 2 | numeric | cpp | 28 | 0 | 0.033/0.037/0.060 | 0.006 | 0 | 0.0 |
| quadratic | 2 | numeric | rust | 28 | 0 | 0.012/0.014/0.027 | 0.002 | 0 | 0.0 |
| quadratic | 2 | analytic | cpp | 28 | 1 | 0.033/0.036/0.057 | 0.002 | 0 | 0.0 |
| quadratic | 2 | analytic | rust | 28 | 1 | 0.013/0.014/0.026 | 0.002 | 0 | 0.0 |
| quadratic | 5 | numeric | cpp | 71 | 0 | 0.040/0.044/0.063 | 0.003 | 0 | 0.0 |
| quadratic | 5 | numeric | rust | 71 | 0 | 0.019/0.021/0.045 | 0.002 | 0 | 1.3552527156068805e-20 |
| quadratic | 5 | analytic | cpp | 71 | 1 | 0.042/0.046/0.054 | 0.006 | 0 | 0.0 |
| quadratic | 5 | analytic | rust | 71 | 1 | 0.020/0.021/0.032 | 0.002 | 0 | 1.387779442525778e-17 |
| quadratic | 10 | numeric | cpp | 164 | 0 | 0.067/0.071/0.114 | 0.007 | 0 | 0.0 |
| quadratic | 10 | numeric | rust | 164 | 0 | 0.038/0.040/0.048 | 0.004 | 0 | 1.0500551653093122e-15 |
| quadratic | 10 | analytic | cpp | 164 | 1 | 0.067/0.071/0.084 | 0.006 | 0 | 0.0 |
| quadratic | 10 | analytic | rust | 164 | 1 | 0.039/0.041/0.051 | 0.002 | 0 | 9.928517809078225e-16 |
| quadratic | 20 | numeric | cpp | 429 | 0 | 0.185/0.189/0.226 | 0.006 | 0 | 0.0 |
| quadratic | 20 | numeric | rust | 429 | 0 | 0.118/0.119/0.162 | 0.003 | 0 | 6.126929999222111e-16 |
| quadratic | 20 | analytic | cpp | 429 | 1 | 0.185/0.190/0.360 | 0.007 | 0 | 0.0 |
| quadratic | 20 | analytic | rust | 429 | 1 | 0.117/0.119/0.163 | 0.004 | 0 | 1.2467049085938768e-15 |
| quadratic | 50 | numeric | cpp | 1814 | 0 | 1.465/1.483/1.682 | 0.082 | 0 | 0.0 |
| quadratic | 50 | numeric | rust | 1814 | 0 | 0.925/0.945/1.010 | 0.018 | 0 | 2.8148395560859348e-15 |
| quadratic | 50 | analytic | cpp | 1814 | 1 | 1.464/1.483/1.661 | 0.048 | 0 | 0.0 |
| quadratic | 50 | analytic | rust | 1814 | 1 | 0.932/0.949/1.249 | 0.018 | 0 | 2.633671770222324e-15 |
| gaussian | 2 | numeric | cpp | 27 | 0 | 0.041/0.045/0.075 | 0.012 | 0 | 0.0 |
| gaussian | 2 | numeric | rust | 27 | 0 | 0.013/0.016/0.028 | 0.003 | 0 | 1.673166346791285e-15 |
| gaussian | 2 | analytic | cpp | 23 | 2 | 0.039/0.042/0.068 | 0.004 | 0 | 0.0 |
| gaussian | 2 | analytic | rust | 23 | 2 | 0.015/0.016/0.034 | 0.002 | 0 | 0.0 |
| gaussian | 5 | numeric | cpp | 66 | 0 | 0.068/0.073/0.147 | 0.005 | 0 | 0.0 |
| gaussian | 5 | numeric | rust | 66 | 0 | 0.024/0.025/0.046 | 0.002 | 7.71e-13 | 7.955473835409376e-13 |
| gaussian | 5 | analytic | cpp | 56 | 2 | 0.067/0.070/0.107 | 0.003 | 0 | 0.0 |
| gaussian | 5 | analytic | rust | 56 | 2 | 0.023/0.025/0.044 | 0.001 | 7.72e-13 | 8.010907013878095e-13 |
| gaussian | 10 | numeric | cpp | 149 | 0 | 0.189/0.194/0.223 | 0.016 | 0 | 0.0 |
| gaussian | 10 | numeric | rust | 149 | 0 | 0.052/0.054/0.070 | 0.002 | 9.17e-13 | 5.003279357677959e-13 |
| gaussian | 10 | analytic | cpp | 129 | 2 | 0.172/0.177/0.311 | 0.009 | 0 | 0.0 |
| gaussian | 10 | analytic | rust | 129 | 2 | 0.050/0.052/0.083 | 0.003 | 9.17e-13 | 1.4527900296534004e-12 |
| gaussian | 20 | numeric | cpp | 396 | 0 | 0.823/0.836/0.939 | 0.037 | 0 | 0.0 |
| gaussian | 20 | numeric | rust | 396 | 0 | 0.197/0.202/0.250 | 0.009 | 1.24e-12 | 2.25601930794472e-12 |
| gaussian | 20 | analytic | cpp | 354 | 2 | 0.751/0.765/1.744 | 0.027 | 0 | 0.0 |
| gaussian | 20 | analytic | rust | 354 | 2 | 0.184/0.188/0.255 | 0.008 | 1.24e-12 | 1.3836047574960747e-12 |
| gaussian | 50 | numeric | cpp | 1731 | 0 | 8.441/8.626/10.873 | 0.288 | 0 | 0.0 |
| gaussian | 50 | numeric | rust | 1731 | 0 | 1.780/1.823/2.325 | 0.102 | 3.78e-12 | 3.603161215409529e-12 |
| gaussian | 50 | analytic | cpp | 1629 | 2 | 7.958/8.144/9.439 | 0.160 | 0 | 0.0 |
| gaussian | 50 | analytic | rust | 1629 | 2 | 1.688/1.719/3.369 | 0.047 | 3.78e-12 | 2.3714885792903564e-12 |

| Parallel workers | Fits/s min | Median | Max |
|---:|---:|---:|---:|
| 1 | 28966.93 | 35506.72 | 36640.23 |
| 2 | 54449.64 | 64081.64 | 68560.80 |
| 4 | 45428.80 | 103217.97 | 116929.58 |
| 8 | 100863.96 | 154399.86 | 183749.64 |

| Problem | n | Side | Analytic nfcn saved | Analytic time saved (median ms) |
|---|---:|---|---:|---:|
| rosenbrock | 2 | cpp | 76 | 0.000 |
| rosenbrock | 2 | rust | 76 | 0.001 |
| rosenbrock | 5 | cpp | 293 | 0.023 |
| rosenbrock | 5 | rust | 293 | 0.005 |
| rosenbrock | 10 | cpp | 1088 | 0.162 |
| rosenbrock | 10 | rust | 1108 | 0.023 |
| rosenbrock | 20 | cpp | 3512 | 1.025 |
| rosenbrock | 20 | rust | 3540 | 0.154 |
| rosenbrock | 50 | cpp | 15350 | 10.335 |
| rosenbrock | 50 | rust | 15333 | 0.959 |
| quadratic | 2 | cpp | 0 | 0.001 |
| quadratic | 2 | rust | 0 | -0.001 |
| quadratic | 5 | cpp | 0 | -0.002 |
| quadratic | 5 | rust | 0 | -0.000 |
| quadratic | 10 | cpp | 0 | 0.000 |
| quadratic | 10 | rust | 0 | -0.000 |
| quadratic | 20 | cpp | 0 | -0.001 |
| quadratic | 20 | rust | 0 | -0.000 |
| quadratic | 50 | cpp | 0 | -0.000 |
| quadratic | 50 | rust | 0 | -0.004 |
| gaussian | 2 | cpp | 4 | 0.004 |
| gaussian | 2 | rust | 4 | -0.000 |
| gaussian | 5 | cpp | 10 | 0.003 |
| gaussian | 5 | rust | 10 | -0.000 |
| gaussian | 10 | cpp | 20 | 0.017 |
| gaussian | 10 | rust | 20 | 0.002 |
| gaussian | 20 | cpp | 42 | 0.071 |
| gaussian | 20 | rust | 42 | 0.013 |
| gaussian | 50 | cpp | 102 | 0.482 |
| gaussian | 50 | rust | 102 | 0.104 |

Accuracy uses Euclidean distance for parameters and Frobenius distance for covariance. Invalid fits and missing covariance are recorded in results.json; see README.md for the measured gaps.
