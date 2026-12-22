| Problem | n | Mode | Side | Valid | nfcn | ngrad | wall ms min/median/max | IQR ms | Δparams | Relative Δcov |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| rosenbrock | 2 | numeric | cpp | yes | 166 | 0 | 0.057/0.064/0.087 | 0.004 | 0 | 0 |
| rosenbrock | 2 | numeric | rust | yes | 166 | 0 | 0.021/0.023/0.044 | 0.003 | 2.58e-11 | 1.92e-09 |
| rosenbrock | 2 | analytic | cpp | yes | 90 | 19 | 0.056/0.059/0.095 | 0.008 | 0 | 0 |
| rosenbrock | 2 | analytic | rust | yes | 90 | 19 | 0.021/0.022/0.034 | 0.001 | 7.57e-14 | 4.37e-13 |
| rosenbrock | 5 | numeric | cpp | yes | 455 | 0 | 0.105/0.109/0.130 | 0.008 | 0 | 0 |
| rosenbrock | 5 | numeric | rust | yes | 455 | 0 | 0.040/0.043/0.056 | 0.002 | 3.02e-05 | 0.000748 |
| rosenbrock | 5 | analytic | cpp | yes | 162 | 31 | 0.083/0.089/0.111 | 0.011 | 0 | 0 |
| rosenbrock | 5 | analytic | rust | yes | 162 | 31 | 0.034/0.038/0.049 | 0.003 | 1.55e-08 | 1.58e-07 |
| rosenbrock | 10 | numeric | cpp | yes | 1408 | 0 | 0.326/0.338/0.600 | 0.023 | 0 | 0 |
| rosenbrock | 10 | numeric | rust | yes | 1428 | 0 | 0.112/0.117/0.136 | 0.005 | 0.00396 | 0.00989 |
| rosenbrock | 10 | analytic | cpp | yes | 320 | 55 | 0.166/0.172/0.237 | 0.011 | 0 | 0 |
| rosenbrock | 10 | analytic | rust | yes | 320 | 55 | 0.080/0.084/0.115 | 0.008 | 6.75e-10 | 5.08e-09 |
| rosenbrock | 20 | numeric | cpp | INVALID | 4201 | 0 | 1.481/1.514/1.606 | 0.045 | n/a | n/a |
| rosenbrock | 20 | numeric | rust | INVALID | 4235 | 0 | 0.424/0.438/0.495 | 0.024 | n/a | n/a |
| rosenbrock | 20 | analytic | cpp | yes | 689 | 97 | 0.523/0.541/1.392 | 0.040 | 0 | 0 |
| rosenbrock | 20 | analytic | rust | yes | 695 | 97 | 0.287/0.296/0.350 | 0.014 | 0.0045 | 0.0446 |
| rosenbrock | 50 | numeric | cpp | INVALID | 17776 | 0 | 13.664/13.905/14.311 | 0.294 | n/a | n/a |
| rosenbrock | 50 | numeric | rust | INVALID | 17766 | 0 | 3.509/3.707/4.882 | 0.123 | n/a | n/a |
| rosenbrock | 50 | analytic | cpp | yes | 2426 | 221 | 3.839/4.014/4.802 | 0.220 | 0 | 0 |
| rosenbrock | 50 | analytic | rust | yes | 2433 | 223 | 2.585/2.838/3.196 | 0.184 | 0.000956 | 0.0719 |
| quadratic | 2 | numeric | cpp | yes | 28 | 0 | 0.035/0.041/0.070 | 0.003 | 0 | 0 |
| quadratic | 2 | numeric | rust | yes | 28 | 0 | 0.014/0.017/0.038 | 0.002 | 0 | 0 |
| quadratic | 2 | analytic | cpp | yes | 28 | 1 | 0.035/0.041/0.047 | 0.002 | 0 | 0 |
| quadratic | 2 | analytic | rust | yes | 28 | 1 | 0.015/0.017/0.020 | 0.001 | 0 | 0 |
| quadratic | 5 | numeric | cpp | yes | 71 | 0 | 0.047/0.049/0.051 | 0.001 | 0 | 0 |
| quadratic | 5 | numeric | rust | yes | 71 | 0 | 0.021/0.024/0.028 | 0.002 | 0 | 1.35e-20 |
| quadratic | 5 | analytic | cpp | yes | 71 | 1 | 0.044/0.050/0.054 | 0.001 | 0 | 0 |
| quadratic | 5 | analytic | rust | yes | 71 | 1 | 0.021/0.025/0.028 | 0.002 | 0 | 1.38e-17 |
| quadratic | 10 | numeric | cpp | yes | 164 | 0 | 0.068/0.074/0.094 | 0.002 | 0 | 0 |
| quadratic | 10 | numeric | rust | yes | 164 | 0 | 0.038/0.043/0.052 | 0.002 | 0 | 9.8e-16 |
| quadratic | 10 | analytic | cpp | yes | 164 | 1 | 0.068/0.074/0.084 | 0.005 | 0 | 0 |
| quadratic | 10 | analytic | rust | yes | 164 | 1 | 0.040/0.041/0.046 | 0.002 | 0 | 9.27e-16 |
| quadratic | 20 | numeric | cpp | yes | 429 | 0 | 0.188/0.191/0.221 | 0.004 | 0 | 0 |
| quadratic | 20 | numeric | rust | yes | 429 | 0 | 0.118/0.122/0.142 | 0.003 | 0 | 4.83e-16 |
| quadratic | 20 | analytic | cpp | yes | 429 | 1 | 0.184/0.191/0.215 | 0.004 | 0 | 0 |
| quadratic | 20 | analytic | rust | yes | 429 | 1 | 0.118/0.123/0.133 | 0.003 | 0 | 9.82e-16 |
| quadratic | 50 | numeric | cpp | yes | 1814 | 0 | 1.437/1.448/1.491 | 0.019 | 0 | 0 |
| quadratic | 50 | numeric | rust | yes | 1814 | 0 | 0.924/0.936/1.034 | 0.012 | 0 | 1.58e-15 |
| quadratic | 50 | analytic | cpp | yes | 1814 | 1 | 1.418/1.442/1.523 | 0.011 | 0 | 0 |
| quadratic | 50 | analytic | rust | yes | 1814 | 1 | 0.922/0.937/0.957 | 0.010 | 0 | 1.47e-15 |
| gaussian | 2 | numeric | cpp | yes | 30 | 0 | 0.037/0.043/0.048 | 0.002 | 0 | 0 |
| gaussian | 2 | numeric | rust | yes | 30 | 0 | 0.011/0.013/0.017 | 0.001 | 6.51e-19 | 9.58e-17 |
| gaussian | 2 | analytic | cpp | yes | 30 | 2 | 0.039/0.041/0.049 | 0.005 | 0 | 0 |
| gaussian | 2 | analytic | rust | yes | 30 | 2 | 0.013/0.015/0.018 | 0.001 | 4.34e-19 | 2.14e-16 |
| gaussian | 5 | numeric | cpp | yes | 100 | 0 | 0.101/0.105/0.124 | 0.003 | 0 | 0 |
| gaussian | 5 | numeric | rust | yes | 100 | 0 | 0.031/0.033/0.040 | 0.001 | 2.17e-15 | 5.06e-12 |
| gaussian | 5 | analytic | cpp | yes | 80 | 4 | 0.093/0.097/0.103 | 0.003 | 0 | 0 |
| gaussian | 5 | analytic | rust | yes | 80 | 4 | 0.030/0.031/0.054 | 0.002 | 3.22e-16 | 4.87e-12 |
| gaussian | 10 | numeric | cpp | yes | 170 | 0 | 0.555/0.561/0.594 | 0.006 | 0 | 0 |
| gaussian | 10 | numeric | rust | yes | 170 | 0 | 0.134/0.137/0.151 | 0.002 | 2.25e-11 | 8.09e-12 |
| gaussian | 10 | analytic | cpp | yes | 170 | 2 | 0.564/0.572/0.614 | 0.008 | 0 | 0 |
| gaussian | 10 | analytic | rust | yes | 170 | 2 | 0.138/0.140/0.170 | 0.002 | 2.25e-11 | 7.24e-12 |
| gaussian | 20 | numeric | cpp | yes | 435 | 0 | 5.121/5.209/5.456 | 0.142 | 0 | 0 |
| gaussian | 20 | numeric | rust | yes | 435 | 0 | 1.487/1.517/1.659 | 0.032 | 9.56e-12 | 3.53e-12 |
| gaussian | 20 | analytic | cpp | yes | 435 | 2 | 5.191/5.251/5.488 | 0.089 | 0 | 0 |
| gaussian | 20 | analytic | rust | yes | 435 | 2 | 1.505/1.529/1.695 | 0.025 | 9.55e-12 | 3.56e-12 |
| gaussian | 50 | numeric | cpp | yes | 1830 | 0 | 182.524/208.836/221.201 | 10.229 | 0 | 0 |
| gaussian | 50 | numeric | rust | yes | 1830 | 0 | 68.093/69.636/73.754 | 1.553 | 8.99e-12 | 7.26e-12 |
| gaussian | 50 | analytic | cpp | yes | 1830 | 2 | 182.992/211.030/221.443 | 10.814 | 0 | 0 |
| gaussian | 50 | analytic | rust | yes | 1830 | 2 | 68.016/68.903/74.029 | 0.729 | 9e-12 | 3.26e-12 |

| Parallel workers | Fits/s min | Median | Max |
|---:|---:|---:|---:|
| 1 | 28693.14 | 34357.66 | 36031.21 |
| 2 | 57753.50 | 64429.98 | 68127.14 |
| 4 | 69423.50 | 109296.75 | 115116.20 |
| 8 | 103245.79 | 159941.63 | 176425.18 |

| Problem | n | Side | Analytic nfcn saved | Analytic time saved (median ms) |
|---|---:|---|---:|---:|
| rosenbrock | 2 | cpp | 76 | 0.005 |
| rosenbrock | 2 | rust | 76 | 0.002 |
| rosenbrock | 5 | cpp | 293 | 0.020 |
| rosenbrock | 5 | rust | 293 | 0.005 |
| rosenbrock | 10 | cpp | 1088 | 0.165 |
| rosenbrock | 10 | rust | 1108 | 0.033 |
| rosenbrock | 20 | cpp | 3512 | 0.973 |
| rosenbrock | 20 | rust | 3540 | 0.142 |
| rosenbrock | 50 | cpp | 15350 | 9.892 |
| rosenbrock | 50 | rust | 15333 | 0.869 |
| quadratic | 2 | cpp | 0 | -0.000 |
| quadratic | 2 | rust | 0 | -0.001 |
| quadratic | 5 | cpp | 0 | -0.001 |
| quadratic | 5 | rust | 0 | -0.001 |
| quadratic | 10 | cpp | 0 | 0.000 |
| quadratic | 10 | rust | 0 | 0.002 |
| quadratic | 20 | cpp | 0 | -0.000 |
| quadratic | 20 | rust | 0 | -0.001 |
| quadratic | 50 | cpp | 0 | 0.006 |
| quadratic | 50 | rust | 0 | -0.001 |
| gaussian | 2 | cpp | 0 | 0.002 |
| gaussian | 2 | rust | 0 | -0.002 |
| gaussian | 5 | cpp | 20 | 0.008 |
| gaussian | 5 | rust | 20 | 0.002 |
| gaussian | 10 | cpp | 0 | -0.012 |
| gaussian | 10 | rust | 0 | -0.003 |
| gaussian | 20 | cpp | 0 | -0.043 |
| gaussian | 20 | rust | 0 | -0.012 |
| gaussian | 50 | cpp | 0 | -2.194 |
| gaussian | 50 | rust | 0 | 0.733 |

Accuracy uses Euclidean distance for parameters and relative Frobenius distance for covariance. Invalid fits and missing covariance are recorded in results.json; see README.md for the measured gaps.
