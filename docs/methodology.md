# Methodology — Full Write-up

This document contains the full methodological detail behind the pipeline summarized in [`README.md`](../README.md), taken directly from the original notebook's own markdown commentary (translated/organized here, not reworded in substance).

## 1. Pipeline overview (as implemented — matches the notebook exactly)

```mermaid
flowchart LR
    A[Raw RNA-Seq<br/>801 x 20,531] --> B[Variance Filter<br/>threshold=0.01]
    B --> C[StandardScaler]
    C --> D[PCA 95%<br/>exploration only]
    C --> E[Feature Selection<br/>RandomizedSearchCV for k,<br/>then ANOVA+MI+RF weighted score]
    E --> F[PCA 95%<br/>final reduced space]
    F --> G[Clustering<br/>KMeans / GMM / HCA]
    F --> H[Train/Test Split<br/>70/30 stratified]
    H --> I[Classification<br/>6 models, CV k=10]
```

Note the split (`H`) happens **after** feature selection and PCA (`E`, `F`) — this is the notebook's actual order, preserved as-is. See section 3 below.

## 2. Preprocessing decisions

- **Variance threshold = 0.01** (`preprocessing.preprocesar_datos`): removes only near-constant genes. A more aggressive threshold (e.g., the ~6.0 suggested by the raw variance histogram) was deliberately avoided in the original notebook, since it risks discarding low-variance but biologically discriminative genes; that judgment is delegated to the supervised feature-selection step instead.
- **StandardScaler (Z-score)**: RNA-Seq genes have very different expression ranges, and several downstream methods (PCA, distance-based clustering) are scale-sensitive. Z-score was preferred over min-max scaling because it is driven by the overall distribution rather than by minimum/maximum outliers.
- **PCA, first pass (`preprocessing.aplicar_pca`)**: retains the minimum number of components explaining ≥95% variance (capped at 100 for the scree-plot visualization), used to explore structure and to feed LDA/t-SNE. This is exploratory — it does not determine the biomarkers.
- **LDA and t-SNE** (`visualization.aplicar_lda`, `visualization.visualizar_tsne`): used only for 2D visualization / exploratory interpretation. Neither feeds into feature selection, clustering, or the classifiers.
- **Feature selection, `k`** (`feature_selection.buscar_mejor_k`): the number of retained genes was not set arbitrarily — it was chosen via `RandomizedSearchCV` (20 iterations, 5-fold CV) over `k ∈ {50, 100, 150, 200, 300, 500}` combined with a `LogisticRegression(solver='liblinear')` classifier, on the full preprocessed dataset (see limitation below). The best value found was `k=300`.
- **Feature selection, which genes** (`feature_selection.seleccionar_caracteristicas`): combines three criteria — ANOVA F-score (weight 0.4), Mutual Information (weight 0.3), and Random Forest feature importance (weight 0.3) — each normalized to `[0,1]` by its own max before combining, following the multi-measure selection approach of Bustio-Martínez et al. (2021). No single criterion captures all forms of relevance: ANOVA only sees linear class differences, MI captures general statistical dependence without assuming linearity, and Random Forest captures non-linear interactions.
- **Final reduced space** (`feature_selection.construir_espacio_reducido`): PCA (95% variance) applied over the 300 selected biomarkers, yielding 89 components in the notebook's own run. This is purely a compression step for modeling — the interpretable output remains the 300 selected genes, not the PCA components.

## 3. A known methodological limitation: fit-before-split (preserved intentionally)

The pipeline — variance filter, standardization, the `RandomizedSearchCV` search for `k`, the multi-criteria biomarker selection, and the final PCA — is fit on the **entire** dataset before `preprocessing.particionar_datos` creates the train/test split. In practice this means information from what will become the test set (including, via supervised feature selection, its labels) can influence the transformations later applied to the training data. Reported test-set metrics under this setup are optimistic relative to a fully leak-free evaluation.

**This refactor intentionally preserves that behavior**, because the source-of-truth for this project is the original notebook, and the explicit goal of this refactor was byte-for-byte behavioral fidelity to it — not a methodology change. A corrected, leak-free version would:

1. Split first (`preprocessing.particionar_datos`) on the raw data.
2. Fit `preprocesar_datos`, `buscar_mejor_k`, `seleccionar_caracteristicas`, and `construir_espacio_reducido` on `X_train` only, wrapped in a single `sklearn.Pipeline`.
3. Apply `.transform()` (never re-fit) to `X_test`.

This is listed as the first item in the README's "Future Improvements" section rather than implemented here.

## 4. Evaluation metrics used

- **Accuracy**: valid here given the moderate (not severe) class imbalance confirmed in EDA.
- **F1-macro**: unweighted average across classes, so the metric doesn't overstate performance on the majority class (BRCA, 300/801 samples) at the expense of the minority class (COAD, 78/801).
- **AUC-ROC (One-vs-Rest)**: threshold-independent measure of class separability.
- **Adjusted Rand Index (ARI)**: for clustering, compares unsupervised partitions against true labels.
- **10-fold stratified cross-validation**: reported alongside the single held-out test score to show variance across folds.

## 5. Clustering algorithm choices

- **K-Means**: partitional, assumes roughly convex/spherical/similarly-sized clusters; the standard baseline for genomic data.
- **Gaussian Mixture Model**: probabilistic soft assignment, allows elliptical clusters of different sizes/orientations; a patient can partially belong to two clusters, which has biological plausibility when cancer types share molecular pathways.
- **Hierarchical Agglomerative Clustering (Ward linkage)**: does not require pre-specifying `k` for the dendrogram itself, and Ward's criterion minimizes within-cluster variance similarly to K-Means but with a full hierarchy.

In the notebook's own run, K-Means and HCA both achieved ARI > 0.99, while GMM was somewhat lower (ARI ≈ 0.79) — see the notebook's Fase 2 markdown commentary for the full interpretation.

## 6. Classifier choices

Six classifiers spanning different learning paradigms: L1/L2-regularized logistic regression (linear, discriminative), Gaussian Naive Bayes (generative, bayesian), SVM with RBF kernel (max-margin, non-linear), an MLP (128, 64) (non-linear, representation learning), and Random Forest (tree ensemble). Full per-model hyperparameter justification (why `C=10` for SVM, why `alpha=0.001` and `early_stopping=True` for the MLP, why `solver='saga'` for L1, etc.) is in the notebook's own markdown cells, reproduced in `notebooks/01_eda_and_analysis.ipynb`.

## 7. Known limitations

- The fit-before-split issue described in Section 3.
- N=801 is small relative to genomic standards; no independent replication cohort was used.
- The selected genes are **predictive**, not clinically validated **biomarkers** — that distinction matters. Biomarker status requires wet-lab or independent-cohort validation, out of scope here.
- Class imbalance (COAD: 78 vs. BRCA: 300) is moderate and unaddressed by resampling; F1-macro partially mitigates this in reporting, not in training.
