# Neural reconstruction comparison (1% anchors)

Mean per-map RMSE ± sample SD across seeds 11, 22, 33 (dB).

| Method | T1 Full | T1 Non-anchor | T2 Full | T2 Non-anchor | T3 Full | T3 Non-anchor |
|---|---:|---:|---:|---:|---:|---:|
| WallPath-PI (canonical) | 2.967 ± 0.008 | 2.981 ± 0.008 | 4.819 ± 0.006 | 4.839 ± 0.006 | 5.320 ± 0.018 | 5.340 ± 0.019 |
| Direct U-Net | 2.162 ± 0.037 | 2.168 ± 0.037 | 5.156 ± 0.053 | 5.166 ± 0.053 | 6.590 ± 0.147 | 6.600 ± 0.147 |
| Direct U-Net + anchor bias | 2.156 ± 0.030 | 2.163 ± 0.030 | 4.401 ± 0.071 | 4.411 ± 0.071 | 4.969 ± 0.125 | 4.980 ± 0.125 |
| Residual U-Net | **2.085 ± 0.014** | **2.072 ± 0.012** | **3.725 ± 0.098** | **3.725 ± 0.097** | **4.077 ± 0.134** | **4.080 ± 0.132** |
| RadioUNet-S indoor adapter | 2.584 ± 0.041 | 2.595 ± 0.041 | 4.293 ± 0.050 | 4.309 ± 0.050 | 4.607 ± 0.061 | 4.623 ± 0.060 |

Neural source: results/neural_summary.
WallPath-PI source: canonical three-seed benchmark.
The two evaluation pipelines are not strictly paired.
