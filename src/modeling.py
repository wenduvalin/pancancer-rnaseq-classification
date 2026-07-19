"""
Classifier training, cross-validation, evaluation, metrics, and
regularization (L1 vs L2) analysis.

Extracted verbatim from the original notebook:
- `entrenar_clasificadores`  <- Cell 33
- `analizar_regularizacion`  <- Cell 37
"""
import time

import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .config import ROSA_PALETTE


def entrenar_clasificadores(X_train, X_test, y_train, y_test,
                              label_encoder, cv_folds=10, verbose=True):
    """
    Entrena, valida y compara múltiples clasificadores con:
    - Regularización (L1=Lasso, L2=Ridge)
    - Validación cruzada estratificada (k=10)
    - Métricas completas (Accuracy, F1-macro, AUC-OvR)

    Clasificadores:
    - Logistic Regression L1 (Lasso): selección automática de features
    - Logistic Regression L2 (Ridge): más estable
    - Naive Bayes: bayesiano, supuesto independencia
    - SVM (RBF): margen máximo, kernel no lineal
    - MLP: red neuronal shallow
    - Random Forest: ensamble, alta capacidad
    """
    clases = label_encoder.classes_

    clasificadores = {
        'LR-L1 (Lasso)':     LogisticRegression(penalty='l1', solver='saga', C=1.0,
                                                  max_iter=2000, random_state=42,
                                                  multi_class='multinomial'),
        'LR-L2 (Ridge)':     LogisticRegression(penalty='l2', solver='lbfgs', C=1.0,
                                                  max_iter=2000, random_state=42,
                                                  multi_class='multinomial'),
        'Naive Bayes':        GaussianNB(),
        'SVM (RBF)':          SVC(kernel='rbf', C=10, gamma='scale',
                                   probability=True, random_state=42),
        'MLP (Red Neuronal)': MLPClassifier(hidden_layer_sizes=(128, 64),
                                             activation='relu', solver='adam',
                                             alpha=0.001, max_iter=500,
                                             random_state=42, early_stopping=True,
                                             validation_fraction=0.1),
        'Random Forest':      RandomForestClassifier(n_estimators=200, max_depth=None,
                                                      min_samples_split=2, n_jobs=-1,
                                                      random_state=42),
    }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    resultados = {}

    print(f'Entrenando {len(clasificadores)} clasificadores (CV k={cv_folds})...')
    print('─' * 75)

    for nombre, clf in clasificadores.items():
        t0 = time.time()

        # Validación cruzada
        cv_scores = cross_val_score(clf, X_train, y_train, cv=skf,
                                    scoring='accuracy', n_jobs=-1)

        # Entrenar en todos los datos de entrenamiento
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test) if hasattr(clf, 'predict_proba') else None

        acc_test = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr') if y_proba is not None else np.nan

        resultados[nombre] = {
            'clf': clf,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores,
            'acc_test': acc_test,
            'f1_macro': f1,
            'auc_ovr': auc,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'tiempo': time.time() - t0,
        }

        if verbose:
            print(f'  {nombre:<22} CV={cv_scores.mean():.4f}±{cv_scores.std():.4f} | '
                  f'Test={acc_test:.4f} | F1={f1:.4f} | '
                  f'AUC={auc:.4f} | t={time.time()-t0:.1f}s')

    print('─' * 75)
    mejor = max(resultados, key=lambda x: resultados[x]['acc_test'])
    print(f'\n Mejor modelo: {mejor}')
    print(f'     Accuracy Test: {resultados[mejor]["acc_test"]:.4f}')
    print(f'     F1-Macro:      {resultados[mejor]["f1_macro"]:.4f}')

    return resultados, mejor


def analizar_regularizacion(X_train, X_test, y_train, y_test,
                              C_range=None):
    """
    Analiza el efecto del parámetro de regularización C en
    regresión logística L1 y L2.

    C = 1/lambda: C pequeño → más regularización → más sesgo, menos varianza
                  C grande  → menos regularización → menos sesgo, más varianza
    """
    if C_range is None:
        C_range = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results_l1, results_l2 = {'train': [], 'test': [], 'cv': []}, \
                               {'train': [], 'test': [], 'cv': []}

    for C in C_range:
        for penalty, results_dict in [('l1', results_l1), ('l2', results_l2)]:
            solver = 'saga' if penalty == 'l1' else 'lbfgs'
            clf = LogisticRegression(penalty=penalty, C=C, solver=solver,
                                      max_iter=2000, random_state=42,
                                      multi_class='multinomial')
            cv_s = cross_val_score(clf, X_train, y_train, cv=skf, scoring='accuracy')
            clf.fit(X_train, y_train)
            results_dict['train'].append(clf.score(X_train, y_train))
            results_dict['test'].append(clf.score(X_test, y_test))
            results_dict['cv'].append(cv_s.mean())

    # --- FIGURA ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#FFF0F5')

    for ax, (penalty, results_dict, color_train, color_test, color_cv) in zip(
        axes,
        [('L1 (Lasso)', results_l1, ROSA_PALETTE['main'], ROSA_PALETTE['dark'], ROSA_PALETTE['medium']),
         ('L2 (Ridge)', results_l2, ROSA_PALETTE['accent2'], ROSA_PALETTE['deep'], ROSA_PALETTE['accent1'])]
    ):
        ax.semilogx(C_range, results_dict['train'], 'o-', color=color_train,
                    linewidth=2, markersize=7, label='Train')
        ax.semilogx(C_range, results_dict['test'], 's-', color=color_test,
                    linewidth=2, markersize=7, label='Test')
        ax.semilogx(C_range, results_dict['cv'], '^--', color=color_cv,
                    linewidth=2, markersize=7, label='CV (k=5)', alpha=0.8)

        # Marcar zona de sobreajuste y subajuste
        ax.axvspan(C_range[0], 0.05, alpha=0.08, color='blue', label='Subajuste')
        ax.axvspan(10, C_range[-1], alpha=0.08, color='red', label='Sobreajuste')

        ax.set_title(f'Regularización {penalty}\n(C = 1/λ)', fontweight='bold')
        ax.set_xlabel('Parámetro C (escala logarítmica)')
        ax.set_ylabel('Accuracy')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True)
        ax.set_ylim(0.5, 1.05)

    plt.suptitle('Análisis de Regularización — Bias-Variance Tradeoff',
                 fontsize=15, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('regularizacion.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()
