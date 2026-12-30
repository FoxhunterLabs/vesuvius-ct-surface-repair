# S175 — CT-feature ablation and residual risk audit

**Date:** 2026-12-30 (Indianapolis). **Status:** DEVELOPMENT VALIDATION; competitive research evidence, not certified physical unwrapping or prize award. **Source:** S174 research bundle (PHerc. Paris. 4 / Scroll 1). No publication or submission.

## New test

Fit a second HistGradientBoostingRegressor using exactly the archived S174 hyperparameters, labels and lower/control training folds, but only the first four geometric features: harmonic-base depth, nearest-minus-base, distance-to-support and absolute difference. Compare against the archived 46-feature CT-guided model's saved predictions from `upper_oos.npz` and `echo_oos.npz`. No upper or echo labels enter the fit. The model and measurements come from the same April 2026 Scroll 1 CT and previously used reconstructions; these are DEVELOPMENT held-outs, **not independent scans or frozen unseen data**. This ablation was selected after examining the earlier full-model results, and is retrospective.

We reapply the S174 buffer: reject test sites within 1,000 microns of any training vertex (computed in the scan's 2.4 micron voxel scale). Analyze 1.92-mm synthetic gaps, testing sites from four interleaved checkerboard groups. Blocks have at least 400 evaluated pixels, and may be correlated.

| Region | Buffered sites | Geometry-only MAE | CT model MAE | Relative error reduction | CT-better blocks | Severe errors geometry to CT |
|---|---:|---:|---:|---:|---:|---:|
| Upper | 36,028 | 13.0665 um | 6.7447 um | 48.38% | 24/25 | 822 to 441 |
| Echo | 38,120 | 21.7904 um | 15.2887 um | 29.84% | 30/31 | 2,814 to 1,950 |

**Interpretation:** CT features supply a substantive gain beyond this geometry-only boosted-tree counterfactual on both development regions. The earlier comparison against biharmonic reconstruction remains 15.7129 to 6.7447 um (Upper), and 22.197 to 15.2887 um (Echo), but does **not** demonstrate parity with a live production surface solver or a genuinely new scroll. This ablation is an internal stress test, not a new held-out prize validation.

## Severe-error diagnostic (unbuffered; this difference is deliberate)

Comparison against harmonic, directly from original `fit` and `oos` files, shows upper 454 >60 um failures vs harmonic 926; 142 new severe mistakes and 614 severe failures repaired. Echo has 1,950 vs 2,025; 574 new severe mistakes and 649 severe failures repaired. The Echo tail remains a practical weakness even though overall MAE improves. The S175 model-vs-geometry comparison reduces Echo severe failures more substantially (2,814 to 1,950), but harmonic is an important alternative whose tail remains competitive. Do not substitute these distinct baselines.

## Remaining gates

1. Independently compare on **genuine missing mesh gaps**, including known sheet crossings, using blinded physical tracing and CT XY cross sections. Distinguish improved agreement with a December-derived reference from a correct papyrus surface.
2. Validate on another scroll and benchmark against an actual VC3D/Ceres competitor, not merely SciPy approximation or geometry-only ablation. Document failures and sensitivity to acquisition/pitch/guide.
3. Review all source rights and provenance; package code and independently redistributable fixtures only. The source archive contains restricted community data and must not be published. Retest in a clean environment and make standard tifxyz inputs/output practical outside the specific guide geometry.
4. No legible title, independently validated papyrological ink reading, or authentic title mesh has been established. This S175 test cannot support a Title Prize claim.

## Reproduce privately

On the extracted original archive, enter `folds159` and run `python ablation175_fast.py` followed by `python s175_diagnostics.py`. The first script fits one geometry-only model and compares its outputs with cached full-CT S174 predictions; `ablation175.json` records all measured outcomes. The second audits severe failures and block comparisons from cached S174 outputs. Run the original `python replay_check.py` for full S174 reproduction (the original archive recorded a PASS, but this S175 report did not independently rerun that full script). All values are descriptive on the present development cases.

Official rules and deadlines: https://scrollprize.org/prizes ; current monthly deadline December 31, 2026, 11:59 p.m. Pacific = January 1, 2027, 2:59 a.m. Indianapolis. Progress award levels are discretionary beyond a guaranteed $20,000 best monthly submission. The 2027 $50,000 Title Prize deadline is June 25, 2027, 11:59 p.m. Pacific = June 26, 2027, 2:59 a.m. Indianapolis.
