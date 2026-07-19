"""
Preprocessing pipeline: variance filtering, scaling, label encoding, PCA,
and train/test split.

Extracted verbatim from the original notebook:
- `preprocesar_datos`  <- Cell 9
- `aplicar_pca`        <- Cell 11
- `particionar_datos`  <- Cell 31

IMPORTANT (fidelity note): the notebook is the single source of truth for
behavior. `preprocesar_datos`, `aplicar_pca` and the feature-selection step
(see feature_selection.py) are all fit on the FULL dataset, and only
afterwards is `particionar_datos` (train/test split) applied on the already
reduced space (`X_reducido`). This matches the original notebook's execution
order exactly and has been preserved unchanged, as required. No algorithm,
parameter, or execution order was modified.

Hidden-state fix (disclosed): inside `aplicar_pca`, the PC1-vs-PC2 scatter
plot in the original notebook referenced the *global* variable `y_enc`
instead of the function's own `y` parameter (`mask = y_enc == i`). At the
one and only call site in the notebook, `y_enc` and the `y` argument passed
into the function are the exact same array, so this produces byte-identical
output. Because a standalone module has no access to notebook globals, the
reference was rewritten to use the local parameter `y`, which is guaranteed
to hold the identical values. This is the only such substitution made
anywhere in this refactor (see the accompanying analysis for how this was
verified) and it does not change any result.
"""
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA  # noqa: F401 (kept for parity with notebook imports)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold

from . import config
from .config import ROSA_PALETTE, CANCER_COLORS

import matplotlib.pyplot as plt


def preprocesar_datos(X, y, umbral_varianza=0.01, verbose=True):
    """
    Pipeline de preprocesamiento para datos genómicos de alta dimensionalidad.

    Pasos:
    1. Eliminar genes con varianza cero (no informativos)
    2. Filtro de varianza mínima (VarianceThreshold)
    3. Estandarización (StandardScaler)
    4. Codificación de etiquetas

    Parámetros:
    -----------
    X               : pd.DataFrame — Datos crudos
    y               : pd.Series    — Etiquetas
    umbral_varianza : float        — Umbral mínimo de varianza para retener un gen

    Retorna:
    --------
    X_scaled   : np.ndarray   — Datos estandarizados
    y_encoded  : np.ndarray   — Etiquetas numéricas
    le         : LabelEncoder — Para decodificar predicciones
    scaler     : StandardScaler
    mask_genes : pd.Index     — Genes retenidos después del filtro
    """
    D_original = X.shape[1]

    # Paso 1: Eliminar genes con varianza = 0
    var_selector = VarianceThreshold(threshold=umbral_varianza)
    X_filtered = var_selector.fit_transform(X)
    mask = var_selector.get_support()
    genes_retenidos = X.columns[mask]

    if verbose:
        eliminados = D_original - X_filtered.shape[1]
        print(f'Preprocesamiento:')
        print(f'Filtro de varianza (umbral={umbral_varianza}):')
        print(f'     Genes eliminados: {eliminados:,} ({eliminados/D_original*100:.1f}%)')
        print(f'     Genes retenidos:  {X_filtered.shape[1]:,}')

    # Paso 2: Estandarización Z-score
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_filtered)

    if verbose:
        print(f'Estandarización Z-score aplicada')
        print(f'     Media post: {X_scaled.mean():.6f} (≈ 0)')
        print(f'     Std post:   {X_scaled.std():.6f} (≈ 1)')

    # Paso 3: Codificar etiquetas
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    if verbose:
        print(f'   Codificación de etiquetas: {dict(zip(le.classes_, le.transform(le.classes_)))}')
        print(f'\nDimensión final: {X_scaled.shape}')

    return X_scaled, y_encoded, le, scaler, genes_retenidos


def aplicar_pca(X, y, label_encoder, n_components=None, varianza_minima=0.95, verbose=True):
    """
    Aplica PCA y analiza la varianza explicada para seleccionar
    el número óptimo de componentes.

    Criterio: retener el mínimo de componentes que expliquen
    al menos `varianza_minima` de la varianza total.

    Justificación biológica: Las primeras componentes capturan
    los patrones de co-expresión génica más globales.
    """
    clases = label_encoder.classes_
    n_max = min(X.shape[0], X.shape[1], 100)  # Límite razonable para visualización

    # Ajustar PCA completo para análisis de varianza
    pca_full = PCA(n_components=n_max, random_state=42)
    X_pca_full = pca_full.fit_transform(X)

    varianza_acum = np.cumsum(pca_full.explained_variance_ratio_)

    # Determinar número óptimo de componentes
    if n_components is None:
        n_components = np.argmax(varianza_acum >= varianza_minima) + 1

    # --- FIGURA 1: Análisis de varianza explicada ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor('#FFF0F5')

    # Scree plot
    ax = axes[0]
    ax.bar(range(1, 51), pca_full.explained_variance_ratio_[:50] * 100,
           color=[ROSA_PALETTE['main'] if i < n_components else ROSA_PALETTE['pale']
                  for i in range(50)],
           edgecolor='white', linewidth=0.5)
    ax.set_title('Scree Plot — Varianza por Componente', fontweight='bold')
    ax.set_xlabel('Componente Principal')
    ax.set_ylabel('Varianza Explicada (%)')
    ax.axvline(n_components, color=ROSA_PALETTE['deep'], linestyle='--',
               linewidth=2, label=f'CP óptimos: {n_components}')
    ax.legend()
    ax.grid(True, axis='y')

    # Varianza acumulada
    ax = axes[1]
    ax.plot(range(1, n_max + 1), varianza_acum * 100,
            color=ROSA_PALETTE['dark'], linewidth=2.5)
    ax.fill_between(range(1, n_max + 1), varianza_acum * 100,
                    alpha=0.3, color=ROSA_PALETTE['medium'])
    ax.axhline(varianza_minima * 100, color=ROSA_PALETTE['deep'],
               linestyle='--', linewidth=1.5,
               label=f'Umbral: {varianza_minima*100:.0f}%')
    ax.axvline(n_components, color=ROSA_PALETTE['main'],
               linestyle='--', linewidth=2,
               label=f'CP = {n_components} → {varianza_acum[n_components-1]*100:.1f}%')
    ax.set_title('Varianza Acumulada Explicada', fontweight='bold')
    ax.set_xlabel('Número de Componentes')
    ax.set_ylabel('Varianza Acumulada (%)')
    ax.legend()
    ax.grid(True)
    ax.set_xlim(1, n_max)

    # Proyección 2D (PC1 vs PC2)
    ax = axes[2]
    for i, clase in enumerate(clases):
        mask = y == i
        color = CANCER_COLORS.get(clase, config.ROSA_COLORS[i])
        ax.scatter(X_pca_full[mask, 0], X_pca_full[mask, 1],
                   c=color, label=clase, alpha=0.7, s=40,
                   edgecolors='white', linewidth=0.3)
    ax.set_xlabel(f'PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title('Proyección PCA — PC1 vs PC2', fontweight='bold')
    ax.legend(loc='best', markerscale=1.5)
    ax.grid(True)

    plt.suptitle('Análisis de Componentes Principales (PCA)',
                 fontsize=16, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    # Ajustar PCA final
    pca_final = PCA(n_components=n_components, random_state=42)
    X_pca = pca_final.fit_transform(X)

    if verbose:
        print(f'\nPCA-Resumen:')
        print(f'   Componentes seleccionadas: {n_components}')
        print(f'   Varianza explicada:        {varianza_acum[n_components-1]*100:.2f}%')
        print(f'   Reducción dimensional:     {X.shape[1]:,} - {n_components} features')
        print(f'   Factor de compresión:      {X.shape[1]/n_components:.0f}x')

    return X_pca, pca_final, n_components


def particionar_datos(X, y, test_size=0.3, random_state=42, verbose=True):
    """
    Particiona datos con estratificación.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    if verbose:
        print(f'   Train: {X_train.shape[0]} muestras ({(1-test_size)*100:.0f}%)')
        print(f'   Test:  {X_test.shape[0]} muestras ({test_size*100:.0f}%)')
        print(f'   Dimensiones: {X_train.shape[1]} características')

    return X_train, X_test, y_train, y_test
