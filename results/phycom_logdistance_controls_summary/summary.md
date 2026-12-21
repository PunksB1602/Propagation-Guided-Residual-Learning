# Log-distance controls: summary

Controls added after the other results were known. Their configurations, the metrics and the six contrasts were fixed before the runs. All outcomes are reported; no configuration was selected or tuned on Task 2 or Task 3. Anchor rate 1%, anchor seeds 11, 22 and 33, buildings B21-B25.

Differences are comparator minus candidate (dB); positive values favour the candidate. Intervals: 95% building-cluster bootstrap (20,000 resamples, seed 20261021); only five buildings, so intervals are descriptive.

## Task 1

| Method | RMSE | Non-anchor RMSE | MAE | Non-anchor MAE | P90 | Non-anchor P90 | Mean signed error |
|---|---|---|---|---|---|---|---|
| Log-distance prior (anchor-fitted, no learner) | 7.468 ± 0.001 | 7.469 ± 0.001 | 6.009 ± 0.004 | 6.009 ± 0.004 | 12.126 ± 0.003 | 12.127 ± 0.002 | −0.033 ± 0.013 |
| WallPath-PI (multi-wall residual ExtraTrees) | 2.967 ± 0.008 | 2.981 ± 0.008 | 1.921 ± 0.006 | 1.937 ± 0.006 | 4.808 ± 0.016 | 4.832 ± 0.016 | 0.006 ± 0.021 |
| Direct RF | 2.890 ± 0.009 | 2.903 ± 0.009 | 1.898 ± 0.004 | 1.911 ± 0.004 | 4.776 ± 0.016 | 4.798 ± 0.015 | −0.139 ± 0.024 |
| Direct ExtraTrees | 2.878 ± 0.015 | 2.891 ± 0.015 | 1.908 ± 0.010 | 1.921 ± 0.010 | 4.781 ± 0.030 | 4.801 ± 0.030 | −0.183 ± 0.030 |
| Log-distance residual ExtraTrees | 2.665 ± 0.010 | 2.678 ± 0.010 | 1.749 ± 0.005 | 1.763 ± 0.005 | 4.504 ± 0.019 | 4.527 ± 0.019 | 0.014 ± 0.015 |
| Log-distance direct ExtraTrees | 2.643 ± 0.006 | 2.654 ± 0.006 | 1.743 ± 0.004 | 1.754 ± 0.004 | 4.460 ± 0.013 | 4.480 ± 0.013 | −0.165 ± 0.021 |
| Log-distance residual ExtraTrees without explicit wall inputs | 2.794 ± 0.009 | 2.807 ± 0.009 | 1.837 ± 0.006 | 1.853 ± 0.006 | 4.736 ± 0.020 | 4.760 ± 0.020 | 0.007 ± 0.017 |

| Contrast | Metric | Mean diff. | Rel. (%) | Seed SD | Seeds > 0 | Maps won (%) | Buildings > 0 | 95% interval | Omit-one range |
|---|---|---|---|---|---|---|---|---|---|
| C1_residual_vs_direct_target | rmse | −0.022 | −0.8 | 0.006 | 0/3 | 28.0 | 1/5 | [−0.067, 0.036] | [−0.050, −0.006] |
| C1_residual_vs_direct_target | non_anchor_rmse | −0.024 | −0.9 | 0.006 | 0/3 | 27.2 | 1/5 | [−0.069, 0.035] | [−0.051, −0.007] |
| C2_logdistance_table_vs_full_table_direct | rmse | 0.236 | 8.2 | 0.010 | 3/3 | 80.4 | 5/5 | [0.076, 0.417] | [0.152, 0.283] |
| C2_logdistance_table_vs_full_table_direct | non_anchor_rmse | 0.236 | 8.2 | 0.010 | 3/3 | 80.4 | 5/5 | [0.077, 0.417] | [0.153, 0.284] |
| C3_with_vs_without_explicit_wall_inputs | rmse | 0.128 | 4.6 | 0.003 | 3/3 | 94.4 | 5/5 | [0.090, 0.177] | [0.105, 0.142] |
| C3_with_vs_without_explicit_wall_inputs | non_anchor_rmse | 0.129 | 4.6 | 0.003 | 3/3 | 94.4 | 5/5 | [0.091, 0.178] | [0.105, 0.143] |
| C4_no_wall_vs_wallpath_pi | rmse | 0.174 | 5.8 | 0.004 | 3/3 | 74.0 | 4/5 | [0.060, 0.278] | [0.130, 0.222] |
| C4_no_wall_vs_wallpath_pi | non_anchor_rmse | 0.174 | 5.8 | 0.004 | 3/3 | 74.0 | 4/5 | [0.060, 0.279] | [0.130, 0.223] |
| C5_no_wall_vs_direct_extratrees | rmse | 0.085 | 2.9 | 0.010 | 3/3 | 48.8 | 4/5 | [−0.039, 0.264] | [−0.002, 0.128] |
| C5_no_wall_vs_direct_extratrees | non_anchor_rmse | 0.083 | 2.9 | 0.010 | 3/3 | 48.8 | 4/5 | [−0.040, 0.261] | [−0.003, 0.126] |
| C6_no_wall_vs_direct_rf | rmse | 0.096 | 3.3 | 0.005 | 3/3 | 54.0 | 4/5 | [−0.019, 0.247] | [0.023, 0.139] |
| C6_no_wall_vs_direct_rf | non_anchor_rmse | 0.095 | 3.3 | 0.005 | 3/3 | 53.6 | 4/5 | [−0.020, 0.246] | [0.022, 0.138] |

Per-building mean RMSE differences (seed-averaged per map):

| Contrast | B21 | B22 | B23 | B24 | B25 |
|---|---|---|---|---|---|
| C1_residual_vs_direct_target | −0.089 | −0.041 | −0.039 | 0.087 | −0.029 |
| C2_logdistance_table_vs_full_table_direct | 0.325 | 0.188 | 0.051 | 0.045 | 0.569 |
| C3_with_vs_without_explicit_wall_inputs | 0.222 | 0.138 | 0.098 | 0.073 | 0.109 |
| C4_no_wall_vs_wallpath_pi | 0.259 | 0.174 | −0.022 | 0.108 | 0.348 |
| C5_no_wall_vs_direct_extratrees | 0.014 | 0.009 | −0.087 | 0.058 | 0.431 |
| C6_no_wall_vs_direct_rf | 0.025 | 0.032 | −0.076 | 0.109 | 0.391 |

## Task 2

| Method | RMSE | Non-anchor RMSE | MAE | Non-anchor MAE | P90 | Non-anchor P90 | Mean signed error |
|---|---|---|---|---|---|---|---|
| Log-distance prior (anchor-fitted, no learner) | 10.865 ± 0.002 | 10.866 ± 0.002 | 8.819 ± 0.004 | 8.820 ± 0.004 | 17.596 ± 0.013 | 17.597 ± 0.013 | −0.024 ± 0.019 |
| WallPath-PI (multi-wall residual ExtraTrees) | 4.819 ± 0.006 | 4.839 ± 0.006 | 3.254 ± 0.006 | 3.277 ± 0.006 | 7.978 ± 0.007 | 8.011 ± 0.007 | −0.381 ± 0.016 |
| Direct RF | 4.927 ± 0.003 | 4.946 ± 0.003 | 3.427 ± 0.006 | 3.448 ± 0.006 | 8.272 ± 0.009 | 8.302 ± 0.009 | −0.815 ± 0.031 |
| Direct ExtraTrees | 5.519 ± 0.043 | 5.536 ± 0.042 | 4.025 ± 0.044 | 4.040 ± 0.044 | 9.249 ± 0.072 | 9.277 ± 0.072 | −2.075 ± 0.096 |
| Log-distance residual ExtraTrees | 4.292 ± 0.002 | 4.313 ± 0.002 | 2.854 ± 0.004 | 2.876 ± 0.004 | 7.202 ± 0.007 | 7.236 ± 0.007 | −0.106 ± 0.008 |
| Log-distance direct ExtraTrees | 6.016 ± 0.157 | 6.031 ± 0.156 | 4.626 ± 0.159 | 4.638 ± 0.158 | 9.720 ± 0.245 | 9.748 ± 0.244 | −3.239 ± 0.223 |
| Log-distance residual ExtraTrees without explicit wall inputs | 4.424 ± 0.003 | 4.446 ± 0.003 | 2.937 ± 0.007 | 2.961 ± 0.007 | 7.449 ± 0.008 | 7.484 ± 0.008 | −0.076 ± 0.008 |

| Contrast | Metric | Mean diff. | Rel. (%) | Seed SD | Seeds > 0 | Maps won (%) | Buildings > 0 | 95% interval | Omit-one range |
|---|---|---|---|---|---|---|---|---|---|
| C1_residual_vs_direct_target | rmse | 1.723 | 28.6 | 0.158 | 3/3 | 74.9 | 5/5 | [0.959, 2.813] | [1.194, 1.972] |
| C1_residual_vs_direct_target | non_anchor_rmse | 1.718 | 28.5 | 0.158 | 3/3 | 74.5 | 5/5 | [0.954, 2.805] | [1.190, 1.966] |
| C2_logdistance_table_vs_full_table_direct | rmse | −0.497 | −9.0 | 0.130 | 0/3 | 45.5 | 1/5 | [−0.875, −0.079] | [−0.675, −0.346] |
| C2_logdistance_table_vs_full_table_direct | non_anchor_rmse | −0.495 | −8.9 | 0.129 | 0/3 | 45.6 | 1/5 | [−0.873, −0.077] | [−0.673, −0.344] |
| C3_with_vs_without_explicit_wall_inputs | rmse | 0.132 | 3.0 | 0.003 | 3/3 | 93.3 | 5/5 | [0.091, 0.180] | [0.113, 0.147] |
| C3_with_vs_without_explicit_wall_inputs | non_anchor_rmse | 0.133 | 3.0 | 0.003 | 3/3 | 93.5 | 5/5 | [0.092, 0.181] | [0.114, 0.148] |
| C4_no_wall_vs_wallpath_pi | rmse | 0.394 | 8.2 | 0.004 | 3/3 | 78.3 | 5/5 | [0.230, 0.558] | [0.335, 0.440] |
| C4_no_wall_vs_wallpath_pi | non_anchor_rmse | 0.394 | 8.1 | 0.004 | 3/3 | 78.1 | 5/5 | [0.230, 0.557] | [0.334, 0.440] |
| C5_no_wall_vs_direct_extratrees | rmse | 1.095 | 19.8 | 0.041 | 3/3 | 76.7 | 5/5 | [0.509, 1.862] | [0.735, 1.288] |
| C5_no_wall_vs_direct_extratrees | non_anchor_rmse | 1.090 | 19.7 | 0.041 | 3/3 | 76.7 | 5/5 | [0.506, 1.854] | [0.732, 1.282] |
| C6_no_wall_vs_direct_rf | rmse | 0.503 | 10.2 | 0.005 | 3/3 | 73.2 | 5/5 | [0.288, 0.704] | [0.430, 0.589] |
| C6_no_wall_vs_direct_rf | non_anchor_rmse | 0.500 | 10.1 | 0.005 | 3/3 | 73.1 | 5/5 | [0.286, 0.701] | [0.428, 0.586] |

Per-building mean RMSE differences (seed-averaged per map):

| Contrast | B21 | B22 | B23 | B24 | B25 |
|---|---|---|---|---|---|
| C1_residual_vs_direct_target | 3.840 | 0.728 | 1.818 | 1.127 | 1.105 |
| C2_logdistance_table_vs_full_table_direct | −1.100 | −0.231 | −0.807 | −0.560 | 0.215 |
| C3_with_vs_without_explicit_wall_inputs | 0.207 | 0.173 | 0.103 | 0.073 | 0.104 |
| C4_no_wall_vs_wallpath_pi | 0.624 | 0.226 | 0.280 | 0.210 | 0.631 |
| C5_no_wall_vs_direct_extratrees | 2.532 | 0.324 | 0.908 | 0.494 | 1.217 |
| C6_no_wall_vs_direct_rf | 0.792 | 0.158 | 0.598 | 0.295 | 0.670 |

## Task 3

| Method | RMSE | Non-anchor RMSE | MAE | Non-anchor MAE | P90 | Non-anchor P90 | Mean signed error |
|---|---|---|---|---|---|---|---|
| Log-distance prior (anchor-fitted, no learner) | 11.500 ± 0.001 | 11.501 ± 0.001 | 9.367 ± 0.001 | 9.367 ± 0.001 | 18.595 ± 0.003 | 18.596 ± 0.004 | −0.022 ± 0.016 |
| WallPath-PI (multi-wall residual ExtraTrees) | 5.320 ± 0.018 | 5.340 ± 0.019 | 3.735 ± 0.019 | 3.759 ± 0.019 | 8.805 ± 0.029 | 8.836 ± 0.029 | −0.993 ± 0.017 |
| Direct RF | 5.871 ± 0.019 | 5.890 ± 0.019 | 4.314 ± 0.017 | 4.334 ± 0.018 | 9.803 ± 0.030 | 9.830 ± 0.030 | −2.004 ± 0.036 |
| Direct ExtraTrees | 7.767 ± 0.097 | 7.780 ± 0.097 | 6.197 ± 0.111 | 6.208 ± 0.110 | 12.562 ± 0.137 | 12.584 ± 0.136 | −4.916 ± 0.153 |
| Log-distance residual ExtraTrees | 4.501 ± 0.005 | 4.523 ± 0.005 | 3.034 ± 0.005 | 3.058 ± 0.006 | 7.512 ± 0.006 | 7.546 ± 0.006 | −0.296 ± 0.012 |
| Log-distance direct ExtraTrees | 10.076 ± 0.312 | 10.086 ± 0.312 | 8.496 ± 0.338 | 8.505 ± 0.338 | 15.356 ± 0.367 | 15.375 ± 0.367 | −7.762 ± 0.386 |
| Log-distance residual ExtraTrees without explicit wall inputs | 4.563 ± 0.006 | 4.585 ± 0.006 | 3.065 ± 0.008 | 3.091 ± 0.008 | 7.638 ± 0.011 | 7.673 ± 0.011 | −0.079 ± 0.007 |

| Contrast | Metric | Mean diff. | Rel. (%) | Seed SD | Seeds > 0 | Maps won (%) | Buildings > 0 | 95% interval | Omit-one range |
|---|---|---|---|---|---|---|---|---|---|
| C1_residual_vs_direct_target | rmse | 5.574 | 55.3 | 0.315 | 3/3 | 96.6 | 5/5 | [4.439, 7.262] | [4.739, 5.949] |
| C1_residual_vs_direct_target | non_anchor_rmse | 5.564 | 55.2 | 0.314 | 3/3 | 96.5 | 5/5 | [4.429, 7.249] | [4.729, 5.938] |
| C2_logdistance_table_vs_full_table_direct | rmse | −2.309 | −29.7 | 0.290 | 0/3 | 10.0 | 0/5 | [−2.818, −1.811] | [−2.508, −2.088] |
| C2_logdistance_table_vs_full_table_direct | non_anchor_rmse | −2.306 | −29.6 | 0.289 | 0/3 | 10.0 | 0/5 | [−2.816, −1.808] | [−2.505, −2.086] |
| C3_with_vs_without_explicit_wall_inputs | rmse | 0.062 | 1.4 | 0.004 | 3/3 | 71.3 | 5/5 | [0.022, 0.107] | [0.041, 0.076] |
| C3_with_vs_without_explicit_wall_inputs | non_anchor_rmse | 0.063 | 1.4 | 0.004 | 3/3 | 71.4 | 5/5 | [0.023, 0.108] | [0.041, 0.077] |
| C4_no_wall_vs_wallpath_pi | rmse | 0.756 | 14.2 | 0.014 | 3/3 | 88.7 | 5/5 | [0.524, 0.988] | [0.669, 0.840] |
| C4_no_wall_vs_wallpath_pi | non_anchor_rmse | 0.755 | 14.1 | 0.014 | 3/3 | 88.7 | 5/5 | [0.523, 0.986] | [0.668, 0.838] |
| C5_no_wall_vs_direct_extratrees | rmse | 3.203 | 41.2 | 0.092 | 3/3 | 96.5 | 5/5 | [2.294, 4.446] | [2.610, 3.506] |
| C5_no_wall_vs_direct_extratrees | non_anchor_rmse | 3.195 | 41.1 | 0.091 | 3/3 | 96.5 | 5/5 | [2.287, 4.434] | [2.602, 3.497] |
| C6_no_wall_vs_direct_rf | rmse | 1.308 | 22.3 | 0.017 | 3/3 | 95.4 | 5/5 | [0.951, 1.665] | [1.185, 1.459] |
| C6_no_wall_vs_direct_rf | non_anchor_rmse | 1.304 | 22.1 | 0.018 | 3/3 | 95.4 | 5/5 | [0.949, 1.660] | [1.182, 1.455] |

Per-building mean RMSE differences (seed-averaged per map):

| Contrast | B21 | B22 | B23 | B24 | B25 |
|---|---|---|---|---|---|
| C1_residual_vs_direct_target | 8.917 | 4.074 | 5.485 | 4.650 | 4.745 |
| C2_logdistance_table_vs_full_table_direct | −3.191 | −2.005 | −2.514 | −2.322 | −1.512 |
| C3_with_vs_without_explicit_wall_inputs | 0.147 | 0.077 | 0.018 | 0.007 | 0.061 |
| C4_no_wall_vs_wallpath_pi | 1.106 | 0.421 | 0.774 | 0.501 | 0.978 |
| C5_no_wall_vs_direct_extratrees | 5.579 | 1.992 | 2.953 | 2.321 | 3.172 |
| C6_no_wall_vs_direct_rf | 1.798 | 0.702 | 1.697 | 1.011 | 1.331 |

