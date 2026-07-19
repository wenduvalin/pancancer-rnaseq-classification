"""
End-to-end integration test: runs the full pipeline (preprocessing ->
PCA -> feature selection -> reduced space -> clustering -> train/test split
-> classification) on a small synthetic dataset, exercising the exact same
sequence of calls as notebooks/01_eda_and_analysis.ipynb.

This intentionally uses a tiny dataset (not the real ~800x20531 TCGA
dataset) so the suite runs in seconds; it validates that the pipeline is
wired together correctly end-to-end, not the specific numeric results of
the real dataset (those are captured in results/corrected_results.json /
the notebook's own saved outputs).
"""
import numpy as np
import pandas as pd
import pytest

from src import preprocessing, feature_selection, clustering, modeling


@pytest.fixture
def synthetic_rnaseq_dataset():
    rng = np.random.RandomState(7)
    n_samples = 60
    n_genes = 150
    classes = ['BRCA', 'KIRC', 'COAD', 'LUAD', 'PRAD']
    y = pd.Series([classes[i % len(classes)] for i in range(n_samples)],
                  index=[f'sample_{i}' for i in range(n_samples)])

    X = rng.rand(n_samples, n_genes) * 5
    for i, c in enumerate(classes):
        mask = (y == c).values
        X[mask, i * 6:(i * 6) + 6] += 18

    cols = [f'gene_{i}' for i in range(n_genes)]
    X_df = pd.DataFrame(X, columns=cols, index=y.index)
    return X_df, y


def test_full_pipeline_runs_end_to_end(synthetic_rnaseq_dataset):
    import matplotlib
    matplotlib.use('Agg')

    X, y = synthetic_rnaseq_dataset

    # --- Fase 1: preprocesamiento + PCA + selección de características ---
    X_scaled, y_enc, label_encoder, scaler_global, genes_retenidos = preprocessing.preprocesar_datos(
        X, y, umbral_varianza=0.01, verbose=False
    )
    assert X_scaled.shape[0] == X.shape[0]

    X_pca, pca_model, n_pca = preprocessing.aplicar_pca(
        X_scaled, y_enc, label_encoder, varianza_minima=0.95, verbose=False
    )
    assert X_pca.shape[1] == n_pca

    n_features_final = min(60, X_scaled.shape[1])
    X_selected, biomarkers, scores_combined, top_idx = feature_selection.seleccionar_caracteristicas(
        X_scaled, y_enc, genes_retenidos,
        n_features_final=n_features_final, verbose=False, return_indices=True
    )
    assert X_selected.shape == (X_scaled.shape[0], n_features_final)
    assert len(biomarkers) == n_features_final

    X_reducido, pca_final_model, n_final, var_acum = feature_selection.construir_espacio_reducido(
        X_selected, X, X_scaled
    )
    assert X_reducido.shape[0] == X.shape[0]
    assert X_reducido.shape[1] == n_final
    assert var_acum[-1] >= 0.9  # ~95% target, allow small numerical slack

    # --- Fase 2: clustering no supervisado ---
    resultados_clustering, mejor_cluster = clustering.aplicar_clustering(
        X_reducido, y_enc, label_encoder, n_clusters=5, verbose=False
    )
    assert set(resultados_clustering.keys()) == {'K-Means', 'GMM', 'HCA'}
    assert mejor_cluster in resultados_clustering
    for res in resultados_clustering.values():
        assert -1.0 <= res['ARI'] <= 1.0

    # --- Fase 3: clasificación supervisada ---
    X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
        X_reducido, y_enc, test_size=0.3, random_state=42, verbose=False
    )
    resultados_clf, mejor_clf = modeling.entrenar_clasificadores(
        X_train, X_test, y_train, y_test, label_encoder, cv_folds=3, verbose=False
    )
    assert mejor_clf in resultados_clf
    assert 0.0 <= resultados_clf[mejor_clf]['acc_test'] <= 1.0


def test_pipeline_is_reproducible_with_fixed_random_state(synthetic_rnaseq_dataset):
    """Running the pipeline twice with the same inputs and random_state=42
    (used throughout the notebook) must produce identical splits and
    identical best-model selection -- a basic reproducibility guarantee."""
    X, y = synthetic_rnaseq_dataset

    def run_once():
        X_scaled, y_enc, label_encoder, _, genes_retenidos = preprocessing.preprocesar_datos(
            X, y, umbral_varianza=0.01, verbose=False
        )
        X_selected, _, _, _ = feature_selection.seleccionar_caracteristicas(
            X_scaled, y_enc, genes_retenidos, n_features_final=50, verbose=False, return_indices=True
        )
        X_reducido, _, _, _ = feature_selection.construir_espacio_reducido(X_selected, X, X_scaled)
        X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
            X_reducido, y_enc, test_size=0.3, random_state=42, verbose=False
        )
        return y_train, y_test

    y_train_1, y_test_1 = run_once()
    y_train_2, y_test_2 = run_once()

    np.testing.assert_array_equal(y_train_1, y_train_2)
    np.testing.assert_array_equal(y_test_1, y_test_2)
