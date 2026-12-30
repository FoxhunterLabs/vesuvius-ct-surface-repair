# Research record — December 30, 2026

Research lead: Joseph Wells, Foxhunter Labs. AI-assisted computational research. The user reports starting the day's research around 11:00 a.m. and reaching the current project checkpoint around 6:30 p.m. Indianapolis time: **7 hours 30 minutes elapsed**. This is the self-reported session window, not measured compute time or proof of continuous work.

## Evidence checkpoints

- S109: one tentative Π on an outer piece, no validated adjacent letters or legible title.
- S159–S174: identified cross-winding echo and mixed-turn problems; developed a local CT-assisted depth correction, tested it on synthetic masks in real scanned data, exported two tifxyz demonstration meshes, and recorded an offline replay pass.
- S175: fit a geometry-only boosted regressor on the same training folds; both buffered test regions improved relative to that ablation when CT features were included. Severe error diagnostics preserved.
- Repository preparation: original archive SHA-256 digests verified; all S174 and S175 manifest-listed files verified in their original form. S174 learned regression and interpolation comparison, plus S175 geometry-only ablation and residual-risk diagnostics, reran on the private local cached data. All four generated JSONs (blind.json, comparison.json, ablation175.json, s175_diagnostics.json) exactly matched their archived JSON contents. The new staging helper also verified and extracted all 195 S174 and six S175 manifest-listed files without error. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0. The archived full S174 replay result is included. The local repository-preparation environment lacks tifffile, so full CLI/mesh verification was not rerun here.

## Source receipts

| Original private archive | SHA-256 |
|---|---|
| PHercParis4-Research-S174.zip | c9f55b84ef47239c9fe5810cf83d196df3e389cfbf0c708edff204ae0cdb86c9 |
| PHercParis4-S175-Private-Ablation.zip | 5ccde6af0e189d9e73ce21f9b5c13c65115b39d9b2550350df6156df393c13e3 |

Original archive manifests are retained in evidence/ for audit, not as a promise that the private data are present in Git. The S175 archive's report and code are unchanged. See comparison.json, ablation175.json, s175_diagnostics.json, and validation.json for reported evaluation and topology diagnostics.

## Current objective

Develop a reusable, demonstrable local-unwrapping improvement, then validate on genuine holes and independent geometry. Separately pursue a verified title image. This repo is private and no external prize submission, publication, or contact has been made.
