"""
Feature selection: search for the best number of features (k), multi-
criteria biomarker selection (ANOVA + Mutual Information + Random Forest),
and construction of the final reduced space (PCA over selected biomarkers).

Extracted from the original notebook:
- `buscar_mejor_k`             <- Cell 17 (top-level script, wrapped in a
                                   function; no logic changed — see note
                                   below)
- `seleccionar_caracteristicas`<- Cell 18 (already a function, verbatim)
- `construir_espacio_reducido` <- Cell 20 (top-level script, wrapped in a
                                   function; no logic changed)

Wrapping note (disclosed): Cells 17 and 20 in the original notebook were
top-level script cells (not functions) that operated on notebook globals.
To make this code importable/callable from a package, each was wrapped in
a function whose body is byte-for-byte the original cell code, with the
notebook globals it read/wrote turned into function parameters/return
values. No statement, parameter value, random_state, or execution order
was changed — this is a pure "move code into a function" transformation,
not a rewrite of logic.
"""
import numpy as np

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt

from .config import ROSA_PALETTE


def buscar_mejor_k(X_scaled, y_enc):
    """
    Búsqueda aleatoria (RandomizedSearchCV) del mejor número de features (k)
    para SelectKBest(f_classif) combinado con LogisticRegression.

    Extraído verbatim de la Cell 17 del notebook original (código de script
    de nivel superior, aquí envuelto en una función).

    Retorna:
    --------
    random_search : RandomizedSearchCV ya ajustado (`.fit` ejecutado)
    """
    pipeline_rapido = Pipeline([
        ('selector', SelectKBest(f_classif)),
        ('clf', LogisticRegression(random_state=42, solver='liblinear'))
    ])

    param_dist = {
        'selector__k': [50, 100, 150, 200, 300, 500],
        'clf__C':      loguniform(0.01, 10),  # muestrea continuo en log-escala
    }

    random_search = RandomizedSearchCV(
        pipeline_rapido,
        param_dist,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1,
        return_train_score=True
    )

    random_search.fit(X_scaled, y_enc)

    return random_search


def seleccionar_caracteristicas(X, y, genes_retenidos,
                                n_features_final=300, verbose=True,
                                return_indices=False):
    """
    Selección de características usando múltiples criterios de relevancia
    (siguiendo el paper Bustio-Martínez et al., 2021 sobre selección multi-medida).

    Criterios combinados:
    1. ANOVA F-score (análisis de varianza entre clases)
    2. Información Mutua (MI) — captura relaciones no lineales
    3. Importancia por Random Forest (basada en impureza Gini)

    Justificación: Ningún criterio único captura toda la relevancia;
    la combinación reduce el sesgo y mejora la generalización.
    """
    D = X.shape[1]

    print('Selección de características multi-criterio...')
    print(f'   Genes candidatos: {D:,}')
    print(f'   Objetivo: {n_features_final} biomarcadores finales')

    # Criterio 1: ANOVA F-score
    print('   - Calculando ANOVA F-score...')
    selector_f = SelectKBest(f_classif, k='all')
    selector_f.fit(X, y)
    scores_f = selector_f.scores_
    scores_f = np.nan_to_num(scores_f, nan=0)
    rank_f = scores_f / scores_f.max() if scores_f.max() > 0 else scores_f

    # Criterio 2: Información Mutua
    print('   - Calculando Información Mutua...')
    scores_mi = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
    rank_mi = scores_mi / scores_mi.max() if scores_mi.max() > 0 else scores_mi

    # Criterio 3: Random Forest importance
    print('   - Calculando importancia Random Forest...')
    rf_temp = RandomForestClassifier(n_estimators=100, max_features='sqrt',
                                     n_jobs=-1, random_state=42)
    rf_temp.fit(X, y)
    scores_rf = rf_temp.feature_importances_
    rank_rf = scores_rf / scores_rf.max() if scores_rf.max() > 0 else scores_rf

    # Puntaje combinado (promedio ponderado)
    weights = [0.4, 0.3, 0.3]  # ANOVA, MI, RF
    score_combinado = weights[0] * rank_f + weights[1] * rank_mi + weights[2] * rank_rf

    # Seleccionar top features
    top_indices = np.argsort(score_combinado)[::-1][:n_features_final]
    top_genes = genes_retenidos[top_indices]

    # --- FIGURA (sin cambios) ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('#FFF0F5')
    n_show = 30

    # ANOVA
    ax = axes[0, 0]
    top30_f = np.argsort(rank_f)[::-1][:n_show]
    ax.barh(range(n_show), rank_f[top30_f][::-1],
            color=ROSA_PALETTE['main'], edgecolor='white', alpha=0.9)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([genes_retenidos[i].replace('gene_','g') for i in top30_f[::-1]], fontsize=7)
    ax.set_title(f'Top {n_show} Genes — ANOVA F-score', fontweight='bold')
    ax.set_xlabel('Score Normalizado')
    ax.grid(True, axis='x')

    # MI
    ax = axes[0, 1]
    top30_mi = np.argsort(rank_mi)[::-1][:n_show]
    ax.barh(range(n_show), rank_mi[top30_mi][::-1],
            color=ROSA_PALETTE['dark'], edgecolor='white', alpha=0.9)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([genes_retenidos[i].replace('gene_','g') for i in top30_mi[::-1]], fontsize=7)
    ax.set_title(f'Top {n_show} Genes — Información Mutua', fontweight='bold')
    ax.set_xlabel('Score Normalizado')
    ax.grid(True, axis='x')

    # RF
    ax = axes[1, 0]
    top30_rf = np.argsort(rank_rf)[::-1][:n_show]
    ax.barh(range(n_show), rank_rf[top30_rf][::-1],
            color=ROSA_PALETTE['accent1'], edgecolor='white', alpha=0.9)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([genes_retenidos[i].replace('gene_','g') for i in top30_rf[::-1]], fontsize=7)
    ax.set_title(f'Top {n_show} Genes — Random Forest Importance', fontweight='bold')
    ax.set_xlabel('Score Normalizado')
    ax.grid(True, axis='x')

    # Combinado
    ax = axes[1, 1]
    top30_c = top_indices[:n_show]
    colors_bar = plt.cm.RdPu(np.linspace(0.4, 1.0, n_show))[::-1]
    ax.barh(range(n_show), score_combinado[top30_c][::-1],
            color=colors_bar, edgecolor='white', alpha=0.9)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([genes_retenidos[i].replace('gene_','g') for i in top30_c[::-1]], fontsize=7)
    ax.set_title(f'Top {n_show} Biomarcadores — Score Combinado\n(ANOVA×0.4 + MI×0.3 + RF×0.3)',
                 fontweight='bold')
    ax.set_xlabel('Score Combinado Normalizado')
    ax.grid(True, axis='x')

    plt.suptitle('Selección de Características Multi-Criterio\n(Identificación de Biomarcadores)',
                 fontsize=16, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('feature_selection.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    if verbose:
        print(f'\nSelección completada:')
        print(f'   Biomarcadores seleccionados: {n_features_final}')
        print(f'   Reducción: {D:,} → {n_features_final} genes')
        print(f'   Top 5 biomarcadores: {list(top_genes[:5])}')

    # CAMBIO CLAVE
    if return_indices:
        return X[:, top_indices], top_genes, score_combinado, top_indices
    else:
        return X[:, top_indices], top_genes, score_combinado


def construir_espacio_reducido(X_selected, X, X_scaled):
    """
    Construcción del espacio reducido final: PCA sobre los biomarcadores
    seleccionados, conservando el 95% de la varianza explicada.

    Extraído verbatim de la Cell 20 del notebook original (código de script
    de nivel superior, aquí envuelto en una función que recibe los objetos
    que antes eran variables globales del notebook: `X` — datos crudos,
    usado solo para reportar `X.shape[1]` — y `X_scaled` — usado solo para
    reportar `X_scaled.shape[1]`).

    Retorna:
    --------
    X_reducido      : np.ndarray — espacio final reducido
    pca_final_model : PCA ajustado
    n_final         : int — número de componentes retenidos
    var_acum        : np.ndarray — varianza acumulada explicada
    """
    print('Construyendo espacio reducido final...')

    # PCA sobre biomarcadores seleccionados
    pca_final_model = PCA(
        n_components=0.95,   # conservar 95% de varianza
        random_state=42
    )

    X_reducido = pca_final_model.fit_transform(X_selected)

    # Número final de componentes retenidos
    n_final = X_reducido.shape[1]

    # Varianza acumulada
    var_acum = np.cumsum(pca_final_model.explained_variance_ratio_)

    print(f'\nEspacio reducido final:')
    print(f'   Original:    {X.shape[1]:,} genes')
    print(f'   Post filtro: {X_scaled.shape[1]:,} genes')
    print(f'   Post selección: {X_selected.shape[1]} biomarcadores')
    print(f'   Post PCA:    {n_final} componentes ({var_acum[-1]*100:.1f}% varianza)')

    return X_reducido, pca_final_model, n_final, var_acum
