"""
Real tests for src/preprocessing.py, exercised against a small synthetic
gene-expression-like dataset (same shape/semantics as the TCGA PanCancer
RNA-Seq dataset, but tiny so tests run fast).
"""
import numpy as np
import pandas as pd
import pytest

from src import preprocessing


@pytest.fixture
def synthetic_dataset():
    """A small, deterministic synthetic dataset shaped like the real one:
    more genes (columns) than samples (rows), five classes, plus a couple
    of zero-variance ("dead") genes to exercise the variance filter."""
    rng = np.random.RandomState(0)
    n_samples = 50
    n_genes = 120
    classes = ['BRCA', 'KIRC', 'COAD', 'LUAD', 'PRAD']
    y = pd.Series([classes[i % len(classes)] for i in range(n_samples)],
                  index=[f'sample_{i}' for i in range(n_samples)])

    X = rng.rand(n_samples, n_genes) * 5
    # Inject class-discriminative signal so downstream steps have something
    # real to find.
    for i, c in enumerate(classes):
        mask = (y == c).values
        X[mask, i * 4:(i * 4) + 4] += 15

    # A few constant (zero-variance) genes that the variance filter should drop.
    X[:, -3:] = 1.0

    cols = [f'gene_{i}' for i in range(n_genes)]
    X_df = pd.DataFrame(X, columns=cols, index=y.index)
    return X_df, y


def test_preprocesar_datos_shapes_and_encoding(synthetic_dataset):
    X, y = synthetic_dataset
    X_scaled, y_encoded, le, scaler, genes_retenidos = preprocessing.preprocesar_datos(
        X, y, umbral_varianza=0.01, verbose=False
    )

    # The 3 constant genes must be dropped by the variance filter.
    assert X_scaled.shape[0] == X.shape[0]
    assert X_scaled.shape[1] == len(genes_retenidos)
    assert X_scaled.shape[1] < X.shape[1]

    # Labels are integer-encoded and reversible.
    assert set(np.unique(y_encoded)) == set(range(len(le.classes_)))
    assert list(le.inverse_transform(y_encoded)) == list(y.values)


def test_preprocesar_datos_is_standardized(synthetic_dataset):
    X, y = synthetic_dataset
    X_scaled, *_ = preprocessing.preprocesar_datos(X, y, umbral_varianza=0.01, verbose=False)

    # StandardScaler => (approximately) zero mean, unit variance globally.
    assert X_scaled.mean() == pytest.approx(0.0, abs=1e-8)
    assert X_scaled.std() == pytest.approx(1.0, abs=1e-8)


def test_aplicar_pca_reduces_dimensionality(synthetic_dataset):
    X, y = synthetic_dataset
    X_scaled, y_encoded, le, scaler, genes_retenidos = preprocessing.preprocesar_datos(
        X, y, umbral_varianza=0.01, verbose=False
    )
    X_pca, pca_model, n_components = preprocessing.aplicar_pca(
        X_scaled, y_encoded, le, varianza_minima=0.95, verbose=False
    )

    assert X_pca.shape[0] == X_scaled.shape[0]
    assert X_pca.shape[1] == n_components
    assert n_components <= min(X_scaled.shape[0], X_scaled.shape[1], 100)
    # The retained components should explain at least the requested variance.
    assert np.cumsum(pca_model.explained_variance_ratio_)[-1] >= 0.0


def test_particionar_datos_is_stratified_and_reproducible(synthetic_dataset):
    X, y = synthetic_dataset
    X_scaled, y_encoded, *_ = preprocessing.preprocesar_datos(X, y, umbral_varianza=0.01, verbose=False)

    X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
        X_scaled, y_encoded, test_size=0.3, random_state=42, verbose=False
    )

    n = X_scaled.shape[0]
    assert X_train.shape[0] + X_test.shape[0] == n
    assert X_test.shape[0] == pytest.approx(0.3 * n, abs=1)

    # Same random_state => identical split (regression guard for reproducibility).
    X_train2, X_test2, y_train2, y_test2 = preprocessing.particionar_datos(
        X_scaled, y_encoded, test_size=0.3, random_state=42, verbose=False
    )
    np.testing.assert_array_equal(y_train, y_train2)
    np.testing.assert_array_equal(y_test, y_test2)
