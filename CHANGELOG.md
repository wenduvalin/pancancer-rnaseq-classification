# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [3.0.0] — 2026-07-18
### Changed — full notebook-faithful refactor
This release supersedes the 2.x line's methodology changes. The original notebook (`ProyectoFinal_ML2_WendyGuzman.ipynb`) was designated the single source of truth, and `src/` was rebuilt from it directly: every algorithm, hyperparameter, `random_state`, metric, plot, and execution order is an unmodified extraction of the notebook's own code. Concretely, this **reverts** the 2.0.0 "remove data leakage" change and the palette/language changes below, since those were methodology and presentation changes relative to the notebook, not pure refactors — see `docs/methodology.md` for the full, honest accounting of the resulting (known, intentionally preserved) fit-before-split limitation.

Two disclosed, non-behavioral source-level transformations were required to make the notebook's code importable/callable:
- **Hidden global-state fix**: inside `aplicar_pca`'s PC1-vs-PC2 scatter plot, the original notebook cell read the *global* variable `y_enc` instead of the function's own `y` parameter. At the notebook's one call site, both hold identical values, so this produces byte-identical output; the reference was rewritten to use the local parameter (`src/preprocessing.py`), since a standalone module has no access to notebook globals.
- **Script-to-function wrapping**: three originally top-level script cells (the `RandomizedSearchCV` search for `k`, the final-PCA-over-biomarkers cell, and the ARI summary-table cell) were each wrapped verbatim in a function (`feature_selection.buscar_mejor_k`, `feature_selection.construir_espacio_reducido`, `clustering.resumen_ari`) so they can be imported and called from the orchestrator notebook. No statement or value inside them was changed.

Also:
- `requirements.txt` now pins `scikit-learn>=1.3.0,<1.5.0` — the notebook uses `TSNE(..., n_iter=...)` and `LogisticRegression(..., multi_class=...)`, both removed in later scikit-learn releases. This is a compatibility requirement, not a bug.
- Rewrote `README.md` and `docs/methodology.md` to describe the actual delivered pipeline and its known fit-before-split limitation honestly, instead of the "leak-free"/colorblind-palette framing from 2.x.
- Replaced `tests/test_preprocessing.py` and added `tests/test_modeling.py`, `tests/test_pipeline.py` — real tests against the notebook-faithful functions on small synthetic datasets (not the "no leakage" regression test from 2.x, which tested a pipeline shape this version no longer has).
- `results/corrected_results.json` is kept for historical reference only; it was produced by the 2.x (leak-free) methodology and does not correspond to this pipeline. No new results file was generated in this environment since the real ~206 MB dataset isn't available here (see `data/README.md`).

## [2.2.0] — 2026-07-16
### Fixed
- Corrected an inaccurate methodological claim: the README and `src/modeling.py` previously described the hyperparameter search as "nested cross-validation." It is not — it's a single train/test split with CV-based hyperparameter selection confined to the training portion. Language was corrected throughout the README, `docs/methodology.md`, the notebook, and the `select_best_k` docstring. Full nested CV (outer CV loop) is now listed as a future improvement instead.
- Softened "confirming the result isn't an artifact" to "supporting the conclusion that... isn't solely an artifact" — a single clustering analysis doesn't "confirm" anything on its own.
- Clarified what `tests/test_preprocessing.py` actually verifies: not that a `Pipeline` object exists, but a behavioral guarantee (corrupting `X_test` and refitting produces an identical `X_train` transformation).

### Changed
- Shortened the subtitle to a single idea: *"Leak-free machine learning pipeline for classifying five cancer types from 20,531 RNA-Seq gene expression features."*
- Reordered `Highlights` to lead with the classification problem and result, with the leakage fix mentioned last rather than first.
- Added a real confusion matrix image (`images/confusion_matrix.png`, generated from the actual corrected-pipeline run) to the Results section.

## [2.1.0] — 2026-07-16
### Changed
- Rewrote `README.md` for length and tone based on reviewer feedback: cut from a long-form write-up to a scannable ~900-word overview with a "Highlights" block up top; moved full methodology detail (diagram, hyperparameter justification, complete leakage before/after comparison) to `docs/methodology.md`.
- Softened "flawed" framing of the original methodology to neutral, factual language ("an information leakage issue").
- Replaced every instance of "candidate biomarkers" with "candidate predictive genes" — feature-selection scores demonstrate predictive relevance, not clinically validated biomarker status.
- Corrected the claim "the numbers barely move" to the more precise "accuracy moved from effectively 1.00 to 0.9959 — a small but real change."
- Removed the "Portfolio-ready" badge; replaced with a "Tests: passing" badge backed by the actual test suite.

### Added
- `src/visualization.py` — the plotting module referenced in the repository structure but missing from the previous delivery.
- `notebooks/01_eda_and_analysis.ipynb` — the notebook referenced in the repository structure but missing from the previous delivery; imports from `src/` rather than duplicating pipeline logic.
- `docs/methodology.md` — full methodology write-up, split out of the README.

## [2.0.0] — 2026-07-13
### Fixed
- **Critical: removed data leakage.** All preprocessing (variance filter, scaling, feature selection, PCA) is now fit exclusively on the training split, wrapped in a single `sklearn.Pipeline`. Previously these steps were fit on the full dataset before the train/test split existed.
- Removed a stray AI-generated citation artifact (`:contentReference[oaicite:0]{index=0}`) left in a markdown cell from an unedited LLM-assisted draft.
- Removed leftover debug comments and two empty code cells.

### Changed
- Refactored all analysis functions out of the notebook into `src/` modules (`config.py`, `data_loader.py`, `preprocessing.py`, `modeling.py`, `clustering.py`, `visualization.py`).
- Replaced the monochrome pink plotting theme with a colorblind-safe categorical palette (`seaborn` "colorblind") for the 5 cancer classes; pink retained only as a single accent color.
- Re-ran the full classification and clustering pipeline on the corrected code against the original dataset; results published in `results/corrected_results.json` and compared explicitly against the original (leaky) numbers in the README.
- Translated documentation to English for public/portfolio presentation.

### Added
- `README.md` rewritten with business framing, methodology diagram, and an explicit "Methodology Validation" section documenting the leakage bug and its fix.
- `requirements.txt`, `.gitignore`, `LICENSE` (MIT), `CONTRIBUTING.md`.
- `tests/test_preprocessing.py` — regression test asserting the preprocessing pipeline is never fit on test data.

## [1.0.0] — 2025 (original coursework version)
### Added
- Initial exploratory notebook: EDA, PCA/LDA/t-SNE, multi-criteria feature selection, KMeans/GMM/HCA clustering, and six-model classification comparison, developed as a final project for an Advanced Machine Learning course.
