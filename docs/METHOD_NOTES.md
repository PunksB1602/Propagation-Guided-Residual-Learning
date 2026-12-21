# Method notes

These notes describe the methods of this work in enough detail to reproduce them: the residual formulation, WallPath-PI and the other residual learners, their direct counterparts, the ablations and the neural models. The experimental rules, metrics and statistics are in [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md); the point-wise model for the external 3.5 GHz data is described in [external_3p5ghz_validation.md](external_3p5ghz_validation.md).

## Residual decomposition

Propagation-guided residual learning predicts a dense indoor path-loss map as a refitted propagation prior plus a learned correction:

$$\widehat{PL} = PL_{\text{prior}} + \widehat{r}.$$

The prior is fitted separately for each map from its sparse anchor labels. The correction $\widehat{r}$ comes from a regressor trained on the training buildings and then kept frozen; at validation and test time the regressor receives only features computed from the geometry and the sparse anchors. It therefore models the part of the path loss that the fitted prior does not explain. WallPath-PI (`wallpath_extra`) is this formulation with the multi-wall prior and an ExtraTrees regressor. `wallpath_rf` uses a random forest instead, `logdistance_residual_extra` the log-distance prior, and the residual U-Net a convolutional network. Walls are represented on the raster grid by obstruction counts and interface-strength features; continuous wall thickness and incidence angles are not modelled.

## Baselines

Each baseline is fitted on the anchor labels of the target map only. The baselines are compared with the learned models and are also used as their input features.

- Free-space path loss: $\text{FSPL}_{\text{dB}} = 20\log_{10} d + 20\log_{10} f - 147.55$, with $d$ in metres, floored at `min_distance_m`, and $f$ in hertz. It has no fitted parameters.
- Log-distance: ridge regression (penalty $10^{-6}$) of path loss on $10\log_{10}(d/d_0)$ with $d_0 = 1$ m, fitted on the anchors of each map. With fewer than two anchors the prediction is the anchor mean.
- Multi-wall: the log-distance regressor plus the number of wall pixels of each material class along the Bresenham ray from the transmitter to the pixel, fitted by the same ridge regression. With fewer anchors than max(2, number of regressors) the log-distance fit is used instead.
- Inverse-distance weighting: interpolation of the anchor path loss with power 2. Pixels outside the query set take the anchor mean.
- Multi-wall residual IDW: the multi-wall prediction plus an IDW interpolation of the anchor residuals, $PL_{\text{multi-wall}} + \text{IDW}(r_{\text{anchor}})$. This is the strongest baseline without a learned model.

## Features

The ICASSP data provide raster images rather than vector floor plans, so the geometry features are computed by ray marching on the grid. For each valid receiver pixel a Bresenham ray is traced from the transmitter. This gives the Euclidean distance and its logarithm, the free-space path loss, a line-of-sight indicator, the number of wall pixels along the ray and their fraction of the ray, the same count per material class, and, where the channels exist, the transmittance and reflectance summed along the ray. The material classes are the interface-strength proxy classes of the converter ([preprocessing_icassp2025.md](preprocessing_icassp2025.md)). The anchor features are an IDW estimate of the anchor residual, the residuals and pixel distances of the four nearest anchors, and the anchor density of the map. The baseline predictions above are added as further columns. The geometry maps depend only on the building and the transmitter position and can be cached across runs ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

The learned methods differ in their target and in the columns they may use; both are given in the method tables of `README.md` and enforced in `src/wallpath_pi/training/pipeline.py`. The full feature table has 27 columns.

## Residual and direct pairs

A direct learner predicts the path loss itself; the fitted prior is then only one of its inputs and is not added back. Each residual learner has a direct counterpart with the same inputs, so that the two differ in the prediction target:

| Residual learner | Direct counterpart | Inputs |
|---|---|---|
| `wallpath_extra` (WallPath-PI) | `direct_extra_all_features` | Full table, 27 columns |
| `wallpath_rf` | `direct_rf_all_features` | Full table, 27 columns |
| `logdistance_residual_extra` | `logdistance_direct_extra` | Log-distance table, 25 columns |
| Residual U-Net | Direct U-Net | Full table as rasters, plus the anchor mask |

The log-distance pair is the strictest. Its two models share the source pixels, the inputs, the ExtraTrees settings and the random state, and differ only in the target.

## Log-distance prior

`logdistance_residual_extra` replaces the multi-wall prior by the log-distance prior. Its table has 25 columns: the two multi-wall prediction columns are left out, and the anchor-residual features are computed against the fitted log-distance prior. The wall and material features stay in. The source pixels, anchor masks and ExtraTrees settings are those of `wallpath_extra`.

`logdistance_residual_extra_no_wall` also leaves out the eight line-of-sight, wall and material columns, which leaves 17. The anchor residuals are observations and can still reflect walls, so this model has no explicit wall input but is not blind to walls.

## Ablations of the multi-wall model

`wallpath_extra_no_mw_channels` is `wallpath_extra` without the two multi-wall prediction columns. The prior, the target and the anchor-residual features are unchanged.

Three `ablation_*` models complete a 2 × 2 design with `wallpath_extra`. One factor is the base that is added back to the learned correction. The other is whether the learner receives the six columns that hold residual values: the IDW estimate of the anchor residual, the residuals of the four nearest anchors and the multi-wall residual-IDW prediction.

| Method | Base | Columns |
|---|---|---|
| `wallpath_extra` | Multi-wall | 27 |
| `ablation_mw_no_residual_context` | Multi-wall | 21 |
| `ablation_mwidw_full` | Multi-wall residual IDW | 27 |
| `ablation_mwidw_no_residual_context` | Multi-wall residual IDW | 21 |

The four models share the ExtraTrees settings, the source anchor masks, the number of sampled source pixels and the random state.

## Bias correction of the direct models

The `_bias_calibrated` variants of the two all-feature direct models add a per-map offset, fitted on the anchors, to the frozen model. The `_bias_crossfit` variants estimate the offset out of fold, so that no anchor's own label enters the offset applied to it. Both are computed at evaluation time, and no model is retrained.

## Neural models

The direct and the residual U-Net share one architecture (`src/wallpath_pi/models/unet.py`): a five-level encoder–decoder with widths 32 to 512, two 3 × 3 convolutions with GroupNorm and ReLU per level, and 7,770,241 parameters. Their inputs are the columns of the full feature table written onto the raster, plus the anchor mask. The direct U-Net predicts path loss. The residual U-Net predicts path loss minus the anchor-fitted multi-wall prior, which is added back. Both are trained on 256 × 256 crops with a mean squared error over the valid non-anchor pixels, for 36 and 45 epochs. These durations were selected on buildings B17–B20 with training on B1–B16, before the final training on B1–B20. The anchor-bias variant of the direct U-Net adds the mean of observed minus predicted path loss over the anchors of each map.

RadioUNet-S is the two-stage `RadioWNet` of the authors' repository (<https://github.com/RonLevie/RadioUNet>, MIT licence), adapted to the indoor maps. It has five input channels (reflectance, transmittance, a transmitter raster, the sparse gain at the anchors and the anchor mask), predicts the gain 160 − path loss, and is trained for 40 and 68 epochs in its two stages. It is an adaptation and does not reproduce the published benchmark. The upstream code is not included; `configs/neural_experiment_manifest.json` gives the pinned commit and the commands.

The neural models use the building split, the anchor masks and the metric code of the tree models but separate training scripts, so their comparison with the tree models is not paired map by map.
