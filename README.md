# CT-guided local papyrus surface repair

**Foxhunter Labs / Joseph Wells — independent, AI-assisted research for the Vesuvius Challenge**  
**PHerc. Paris. 4 (Scroll 1) · S174–S175 · December 30, 2026**

A working prototype for local virtual unwrapping: reconstruct missing coordinates on an aligned papyrus guide mesh by first filling depth harmonically and then learning a correction from nearby measured geometry and depth-resolved X-ray density. The output is a standard tifxyz quadmesh; the solver preserves observed mesh coordinates. This is a surface-repair contribution, **not an ink detector, discovery of a title, or a prize award**.

## Contribution

- A 46-feature histogram gradient-boosted regression on CT profiles and local geometry, used to adjust a harmonic fill. Training is confined to lower/control regions.
- A private replayable benchmark on real CT data: four interleaved checkerboard masks, two artificial gap widths, two separate evaluation areas, and a 1 mm buffer from training vertices.
- A standard-format export example, geometric integrity diagnostics, and a geometry-only ablation demonstrating the incremental value of CT features.
- Transparent reporting of large errors, failure cases, data provenance, and limitations.

## Results

Mean absolute error along the guide normal, in µm, relative to a **same-acquisition reconstructed surface** (not independent physical ground truth). Volume 20260411134726, native sampling 2.4 µm; guide grid 48 µm. The positions are reused across the two widths.

| Region | Gap | Buffered positions | Nearest | Harmonic | Biharmonic | CT correction | Biharmonic → CT reduction | Errors >60 µm, biharmonic → CT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upper | 0.96 mm | 36,028 | 10.4544 | 9.9776 | 7.1199 | 4.5962 | 35.4% | 158 → 43 |
| Upper | 1.92 mm | 36,028 | 14.5910 | 14.2510 | 15.7129 | 6.7447 | 57.1% | 1,307 → 441 |
| Echo | 0.96 mm | 38,120 | 15.9062 | 14.7150 | 10.3808 | 9.9463 | 4.2% | 218 → 678 |
| Echo | 1.92 mm | 38,120 | 23.8850 | 21.3103 | 22.1970 | 15.2887 | 31.1% | 2,816 → 1,950 |

**S175 geometry-only ablation (1.92 mm gaps):**

| Region | Geometry-only MAE | Full CT MAE | Relative reduction | CT-better blocks | Errors >60 µm |
|---|---:|---:|---:|---:|---:|
| Upper | 13.0665 | 6.7447 | 48.38% | 24 / 25 | 822 → 441 |
| Echo | 21.7904 | 15.2887 | 29.84% | 30 / 31 | 2,814 → 1,950 |

There are 74,148 buffered evaluation positions across these two regions, not 148,296 independent measurements. Training used 60,927 distinct vertices, each repeated at two mask widths. The echo 0.96 mm result has **more severe errors despite a lower mean**, and the echo 1.92 mm model introduces some new severe errors compared with harmonic interpolation. See [the full S175 audit](evidence/S175-REPORT.md).

## Reproduction

This repository preserves source and tabulated results only. It intentionally excludes third-party CT data, meshes, ink maps, model weights and their derived image renders. The private S174 and S175 archives remain with the researcher; they are required for the original benchmark. These archives must not be distributed as-is.

1. Obtain authorized local copies of `PHercParis4-Research-S174.zip` and `PHercParis4-S175-Private-Ablation.zip`.
2. From the repo root, verify and unpack into a new local directory **outside the repository**:

       python tools/stage_private_replay.py /path/to/PHercParis4-Research-S174.zip /path/to/PHercParis4-S175-Private-Ablation.zip /path/to/private-replay

3. In the staged `folds159` directory, install the pinned dependencies in a Python 3.12 virtual environment:

       python -m pip install -r requirements.txt
       python replay_check.py
       python ablation175_fast.py
       python s175_diagnostics.py

4. Run the CLI example from that staged directory:

       python mesh.py --apply example/upper/base.tifxyz example/upper/partial.tifxyz example/upper/profiles.npz result.tifxyz

The original S174 archive records a successful full offline replay and mesh CLI verification. A fresh December 30 repository-preparation run reproduced both S174 numerical regression/comparison JSONs and both S175 JSONs exactly; see [research record](docs/RESEARCH-RECORD.md) for test scope. The original input contract and field definitions are in [the archived method README](folds159/README.md).

## Limitations / release gate

- Results are development holdouts, not independent scans or unseen scrolls. The reference intersects July guide normals with December strip 023 from the same CT acquisition. A close fit cannot establish actual physical sheet identity.
- Artificial masked gaps do not prove recovery of genuine missing or folded surfaces. The method requires a co-registered guide and constrained pitch/profile calibration.
- No successful comparison against a production VC3D/Ceres solver; an unconverged SciPy approximation is excluded from claims.
- A separate validation on genuine gaps, independent tracing, a different scroll, and a rights review remain outstanding.
- No legible title or verified first column has been discovered; no prize has been submitted or awarded.

See [provenance and rights](docs/RIGHTS.md), [record of work](docs/RESEARCH-RECORD.md), and the [current official prize rules](https://scrollprize.org/prizes). This is independent research, not affiliation or employment with the Vesuvius Challenge.
