# PHerc. Paris. 4  |  Local surface repair

**Private research copy • 30 December 2026 • S159–S174**

The working result is a CT-guided correction to interpolated papyrus surface depth. It predicts missing coordinates on a co-registered guide mesh. The task is local virtual unwrapping. There is no title reading. Start with Surface-check.png, Texture.png, comparison.json and the two example directories. Each example contains real geometry, an artificial mask and an estimated tifxyz mesh with a separate diagnostic mask. The upper and echo regions were omitted when fitting the regression.

## What the comparison supports

Real April 2026 Scroll 1 CT, volume 20260411134726. Reference depths come from intersections of normals on the July surface with December strip 023, both reconstructions of that acquisition. This is a test of matching a hidden reference surface. Both reference and guide can be wrong. A model that fits this target has not necessarily identified the correct physical sheet. It cannot infer a title from density.

The table reports mean absolute distance along the normal in µm. A conservative buffer drops test points within 1 mm of any vertex in either training crop. Each width uses the same evaluable positions split into four disjoint checkerboard groups. The groups are interleaved, so spatial autocorrelation is expected. The number of positions must not be doubled for the two widths.

| Region | Gap width | Positions | Nearest depth | Harmonic | Biharmonic | Learned CT | Over 60 µm, biharmonic → CT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upper | 0.96 mm | 36,028 | 10.45 | 9.98 | 7.12 | 4.60 | 158 → 43 |
| Upper | 1.92 mm | 36,028 | 14.59 | 14.25 | 15.71 | 6.74 | 1,307 → 441 |
| Echo | 0.96 mm | 38,120 | 15.91 | 14.72 | 10.38 | 9.95 | 218 → 678 |
| Echo | 1.92 mm | 38,120 | 23.88 | 21.31 | 22.20 | 15.29 | 2,816 → 1,950 |

The 1.92 mm results are strongest. Against biharmonic interpolation, the mean improved on 25 of 25 qualifying upper squares and 19 of 31 echo squares. A qualifying square has at least 25% test support. The 0.96 mm echo comparison has more errors above 60 µm despite a small mean improvement. Inspect these before any release. Neither method verifies actual sheet crossings. Edge lengths and oriented triangles provide additional diagnostics only. In validation.json the three entries per width are harmonic, learned and reference. The learned mesh had zero reversed triangles and no tested edge over 96 µm. A separate SciPy approximation of an established inpainting objective reached the iteration limit in every tested block. It is excluded from competitive comparisons. No claim is made against the Ceres implementation or a current benchmark leader.

## Offline reproduction

Use Python 3.12, a CPU and a fresh extracted copy. The tested libraries are pinned in requirements.txt. Run these commands inside folds159. Outputs are regenerated, so verify the archive manifest first. The default path uses no network, login, GPU or model downloads. The complete archive contains restricted community data and is for private review.

    python -m pip install -r requirements.txt
    python replay_check.py
    python mesh.py --demo my_test
    python plate.py
    python rendered.py

The first script fits the regressor from the cached training folds, evaluates held-out regions and interpolation baselines, checks mesh integrity, then independently reconstructs the exported upper test case using the file interface. Scores can differ slightly across library versions. The independent command tests coordinate equivalence at 0.05 native voxel absolute tolerance. The two demonstration meshes use a single fixed group of 0.96 mm test squares covering the center of the crop. The plates show the entire example, without the additional 1 mm evaluation buffer. Their means therefore differ from the summary. Measured input coordinates must stay unchanged. Blue cells are unavailable.

To run just the file interface, choose an output directory that does not exist.

    python mesh.py --apply example/upper/base.tifxyz example/upper/partial.tifxyz example/upper/profiles.npz result.tifxyz

The base surface is a complete July guide in native 2.4 µm XYZ voxels on a grid of 48 µm, scale 0.05. The partial surface has exactly the same chart and -1 in absent cells. Known points must lie on the guide normals. Profiles.npz supplies unit XYZ normals as normals[H,W,3], requested missing vertices as boolean mask[H,W], and CT intensities profiles[H,W,57] at −268.8 to +268.8 µm in 9.6 µm steps. Use the July column derivative crossed with the row derivative. The output is a new tifxyz plus diagnostic.npz. Never use predictions in unobserved areas of the diagnostic array outside the requested mask. This prototype assumes the specified pitch, intensity calibration, orientation, and an aligned guide. It does not start from an arbitrary volume.

## Audit trail

1. project.py intersects July normals with two triangulations of a compact December crop. choose.py uses a fixed 48/76.8 pitch ratio and an intercept (234,136) determined from control correspondences, then selects a consistent turn. Two diagonal estimates must agree within 9.6 µm and one December grid step. Other filters require acceptable vertex grades, nonzero map support, compatible normal direction and locally smooth mapping. A supplied score must be readable to enter the geometry subset. Neither its ink threshold nor its letter class is a regression feature.
2. The stricter four-map test in choice.json also requires the Hecate domain, depth under 60 µm and a 24 µm margin over a competing branch. The score cutoffs were 127.5 for Hecate, 125 for December, 80 for V3 and Student at one common depth within ±19.2 µm. The same-branch filter alone leaves 4 echo points. Interpolating triangles admits new sites and gives 11 echo points. Different coverage makes these descriptive counts, never specificity estimates. The four maps are dependent.
3. To rebuild training arrays, run python fit.py then run python -c "from fit import case; case('upper'); case('echo')". Re-run replay_check.py. Fit uses measured partial geometry along the selected winding out to 140 µm and does not require a positive ink result. It models the difference between the hidden depth and a four-neighbor discrete Laplace fill. A simple signed CT entry correction helped means but increased several severe errors. The learned correction uses histogram gradient boosted trees with 46 features comprising local depth, deviation from nearest measurement, distance to support and two scales of sampled CT intensity. Training uses 60,927 distinct known-text and lower sites twice for two gap widths, not 121,854 independent sites. Neither test region is used to train it.
4. The separate upper and echo evaluation regions are from the same scroll. Upper comes as close as 448.79 µm to training geometry, so the buffered comparison excludes 1,152 upper vertices. No echo vertex was within 1 mm. These are development tests. A new scroll, authentic unresolved holes and an independent sheet tracing would strengthen validation. Training isolation of the third-party ink models is unresolved. Do not use these scores as proof of title discovery.
5. For the independent scan-input check, verify.py uses two level-0 April tiles pooled at 4³ voxels, compared against level 2. Eight cached studio outputs come from the public model described below. They do not enter the regression. The optional acquisition scripts require network access. Remove the relevant cache only from a scratch copy. curtain.py samples the public CT pyramid. Use build('upper') and build('echo') as well as the main program. xy.py reads original slices. sections.py samples the native tiles. ink.py additionally needs the upstream runtime, inference.py and model.py in ../studio_work plus the verified safetensors checkpoint at ../studio_work/model.pt. Model weights are omitted.
6. The root research archive has supplementary scripts from December coverage, ray intersection and line-search experiments. They use source caches described in the accompanying notes. For the geometry check run winding.py, controls.py and audit.py in december159. In depth159 run planes.py, native.py, unroll.py then figure.py. In newlead159 run stripes.py and check.py. Generated scores are diagnostic. Do not publish the archive.

## Provenance and rights

- Vesuvius Challenge, EduceLab and Institut de France. Scroll 1 / PHerc. Paris. 4. https://scrollprize.org/prizes and https://scrollprize.org/winners
- July mesh 20260701183124-w010-027. See ../tschu145/download.json. Forrest’s December 29 preliminary max-unroll strip 023 and predictions have upstream terms including CC BY-NC 4.0. Preserve attribution. https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/segments/max-unroll-20261229/
- Yohann Tschudi’s Hecate review selections and established echo. https://gitlab.com/yohanntschudi/phercparis4-depth-echoes
- Community methods reviewed include https://github.com/Zihao-Liu-Leo/vc-cycle-sheet and https://github.com/ScrollPrize/villa/blob/main/volume-cartographer/core/src/InpaintSurface.cpp . Neither application was run as an official baseline. See rim.py for the excluded numerical comparison.
- Priyank Aranke’s Studio checkpoint https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/tag/studio-softloss-20261023 . Verified SHA-256 96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90.
- No third-party files are relicensed. This is a private review copy, not the submission. A prize release would require a separate permissions review, code-only packaging and a permissive license for the method.
