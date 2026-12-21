# Controlled 2x2 factorial ablation (1% anchors)

Mean per-map full-grid RMSE ± sample SD across matched seeds 11, 22, 33 (dB).

| Cell | Prediction base | Residual context | Features | Task 1 | Task 2 | Task 3 |
|---|---|---|---:|---:|---:|---:|
| A | MW | Present | 27 | 2.967 ± 0.008 | 4.819 ± 0.006 | **5.320 ± 0.018** |
| B | MW | Omitted | 21 | 4.879 ± 0.014 | 8.307 ± 0.023 | 10.885 ± 0.059 |
| C | MW+RIDW | Present | 27 | **2.911 ± 0.005** | **4.782 ± 0.025** | 5.329 ± 0.073 |
| D | MW+RIDW | Omitted | 21 | 3.144 ± 0.012 | 5.298 ± 0.057 | 6.354 ± 0.191 |

Reduced-context models still use anchors when fitting their prediction base.
