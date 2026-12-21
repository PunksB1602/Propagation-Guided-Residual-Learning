# Frozen transfer — full-grid and non-anchor RMSE

Task 1 source models; Tasks 2/3 target evaluation with 1% anchors. Mean ± sample SD across seeds 11, 22, 33 (dB). Bold marks the lowest error among the methods listed, not including separately reported neural baselines.

| Method | Task 2 full grid | Task 2 non-anchor | Task 3 full grid | Task 3 non-anchor |
|---|---:|---:|---:|---:|
| WallPath-PI | 4.819 ± 0.006 | 4.839 ± 0.006 | 5.320 ± 0.018 | 5.340 ± 0.019 |
| WallPath-RF | 5.240 ± 0.036 | 5.259 ± 0.036 | 6.300 ± 0.084 | 6.318 ± 0.083 |
| WallPath-Calibrated | 5.134 ± 0.040 | 5.155 ± 0.040 | 6.276 ± 0.079 | 6.298 ± 0.079 |
| Direct RF | 4.927 ± 0.003 | 4.946 ± 0.003 | 5.871 ± 0.019 | 5.890 ± 0.019 |
| Direct ExtraTrees | 5.519 ± 0.043 | 5.536 ± 0.042 | 7.767 ± 0.097 | 7.780 ± 0.097 |
| Multi-wall residual IDW | 5.627 ± 0.012 | 5.656 ± 0.012 | 5.856 ± 0.003 | 5.886 ± 0.003 |
| Direct RF + cross-fitted bias | 4.797 ± 0.003 | 4.816 ± 0.003 | 5.402 ± 0.013 | 5.421 ± 0.013 |
| Direct ExtraTrees + cross-fitted bias | 4.900 ± 0.003 | 4.918 ± 0.003 | 5.657 ± 0.020 | 5.674 ± 0.020 |
| Log-distance residual ExtraTrees | **4.292 ± 0.002** | **4.313 ± 0.002** | **4.501 ± 0.005** | **4.523 ± 0.005** |
