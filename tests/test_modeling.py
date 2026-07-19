"""
Real tests for src/modeling.py, exercised against a small synthetic
reduced-feature-space dataset (analogous to X_reducido in the notebook).
"""
import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder

from src import modeling, preprocessing


@pytest.fixture
def synthetic_reduced_space():
    """A small, linearly-separable-ish reduced space (like the PCA output
    the notebook feeds into `entrenar_clasificadores`)."""
    rng = np.random.RandomState(1)
    n_per_class = 16
    classes = ['BRCA', 'KIRC', 'COAD', 'LUAD', 'PRAD']
    n_features = 10

    X_parts, y_parts = [], []
    for i, c in enumerate(classes):
        center = rng.randn(n_features) * 5
        X_parts.append(rng.randn(n_per_class, n_features) + center)
        y_parts.append([c] * n_per_class)

    X = np.vstack(X_parts)
    y = np.array([label for group in y_parts for label in group])

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, le


def test_entrenar_clasificadores_returns_all_expected_models(synthetic_reduced_space):
    X, y_encoded, le = synthetic_reduced_space
    X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
        X, y_encoded, test_size=0.3, random_state=42, verbose=False
    )

    resultados, mejor = modeling.entrenar_clasificadores(
        X_train, X_test, y_train, y_test, le, cv_folds=3, verbose=False
    )

    expected_models = {
        'LR-L1 (Lasso)', 'LR-L2 (Ridge)', 'Naive Bayes',
        'SVM (RBF)', 'MLP (Red Neuronal)', 'Random Forest',
    }
    assert set(resultados.keys()) == expected_models
    assert mejor in expected_models

    for nombre, res in resultados.items():
        assert 0.0 <= res['acc_test'] <= 1.0
        assert 0.0 <= res['f1_macro'] <= 1.0
        assert res['cv_scores'].shape[0] == 3
        assert res['y_pred'].shape[0] == X_test.shape[0]


def test_entrenar_clasificadores_selects_best_by_test_accuracy(synthetic_reduced_space):
    X, y_encoded, le = synthetic_reduced_space
    X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
        X, y_encoded, test_size=0.3, random_state=42, verbose=False
    )

    resultados, mejor = modeling.entrenar_clasificadores(
        X_train, X_test, y_train, y_test, le, cv_folds=3, verbose=False
    )

    best_acc = max(r['acc_test'] for r in resultados.values())
    assert resultados[mejor]['acc_test'] == best_acc


def test_analizar_regularizacion_runs_without_error(synthetic_reduced_space):
    import matplotlib
    matplotlib.use('Agg')

    X, y_encoded, le = synthetic_reduced_space
    X_train, X_test, y_train, y_test = preprocessing.particionar_datos(
        X, y_encoded, test_size=0.3, random_state=42, verbose=False
    )

    # Should complete without raising (also implicitly exercises the plot
    # generation code path); a small C_range keeps the test fast.
    modeling.analizar_regularizacion(
        X_train, X_test, y_train, y_test, C_range=[0.01, 1.0, 10.0]
    )
