"""
Plotting functions: color palette preview, exploratory data analysis (EDA),
LDA projection, t-SNE visualization, and classification results dashboards.

Extracted verbatim from the original notebook:
- `mostrar_paleta_colores`             <- Cell 3, second half (palette preview)
- `explorar_datos`                     <- Cell 8
- `aplicar_lda`                        <- Cell 13
- `visualizar_tsne`                    <- Cell 15
- `visualizar_resultados_clasificacion`<- Cell 34

Splitting note (disclosed): the original Cell 3 both (a) set global
matplotlib style / defined the color constants and (b) drew a preview
swatch of the palette. Part (a) lives in `config.py` (constants + global
`plt.rcParams` side effect); part (b) — being purely a plot — was moved
here as `mostrar_paleta_colores()`. Both are called back-to-back from the
orchestrator notebook, in the same order as the original single cell, so
the rendered output is identical; only the code's file location changed.
"""
import time

import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report

from .config import ROSA_PALETTE, CANCER_COLORS, ROSA_COLORS


def mostrar_paleta_colores():
    """Vista previa de la paleta de colores (Cell 3, segunda mitad)."""
    fig, ax = plt.subplots(figsize=(12, 1.5))
    colors_list = list(ROSA_PALETTE.values())
    for i, (name, color) in enumerate(ROSA_PALETTE.items()):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=color))
        ax.text(i + 0.5, 0.5, name, ha='center', va='center', fontsize=7, color='white' if i < 5 else '#4A0030', fontweight='bold')
    ax.set_xlim(0, len(ROSA_PALETTE))
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('Paleta de Colores Rosa — Tema del Proyecto', color='#8B0057', fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.show()


def explorar_datos(X, y, titulo='Dataset', figsize_base=(16, 12)):
    """
    Análisis exploratorio completo adaptado para datos genómicos.
    Genera visualizaciones de distribución, balance de clases y estructura.

    Parámetros:
    -----------
    X     : pd.DataFrame — Matriz de características
    y     : pd.Series    — Etiquetas
    titulo: str          — Título del análisis
    """
    clases = sorted(y.unique())
    cancer_cols = [CANCER_COLORS.get(c, ROSA_COLORS[i % len(ROSA_COLORS)])
                   for i, c in enumerate(clases)]

    fig = plt.figure(figsize=figsize_base)
    fig.patch.set_facecolor('#FFF0F5')
    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # --- 1. Balance de clases ---
    ax1 = fig.add_subplot(gs[0, 0])
    conteos = y.value_counts().reindex(clases)
    bars = ax1.bar(clases, conteos.values, color=cancer_cols,
                   edgecolor='white', linewidth=1.5, width=0.6)
    for bar, val in zip(bars, conteos.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 str(val), ha='center', va='bottom', fontweight='bold',
                 color='#4A0030', fontsize=10)
    ax1.set_title('Distribución de Clases', fontweight='bold', pad=10)
    ax1.set_xlabel('Tipo de Carcinoma')
    ax1.set_ylabel('Número de Muestras')
    ax1.grid(True, axis='y')

    # --- 2. Pie chart de proporciones ---
    ax2 = fig.add_subplot(gs[0, 1])
    wedges, texts, autotexts = ax2.pie(
        conteos.values, labels=clases, colors=cancer_cols,
        autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontweight('bold')
        at.set_fontsize(9)
    ax2.set_title('Proporción por Clase', fontweight='bold', pad=10)

    # --- 3. Distribución global de expresión génica ---
    ax3 = fig.add_subplot(gs[0, 2])
    sample_genes = X.iloc[:, :500].values.flatten()
    ax3.hist(sample_genes, bins=60, color=ROSA_PALETTE['main'],
             alpha=0.8, edgecolor='white', linewidth=0.5)
    ax3.axvline(np.median(sample_genes), color=ROSA_PALETTE['deep'],
                linestyle='--', linewidth=2, label=f'Mediana: {np.median(sample_genes):.2f}')
    ax3.set_title('Distribución de Expresión Génica\n(primeros 500 genes)', fontweight='bold')
    ax3.set_xlabel('Nivel de Expresión')
    ax3.set_ylabel('Frecuencia')
    ax3.legend()
    ax3.grid(True)

    # --- 4. Varianza de genes (top distribución) ---
    ax4 = fig.add_subplot(gs[1, 0])
    varianzas = X.var(axis=0)
    ax4.hist(varianzas, bins=80, color=ROSA_PALETTE['dark'],
             alpha=0.85, edgecolor='white', linewidth=0.3)
    p95 = np.percentile(varianzas, 95)
    ax4.axvline(p95, color=ROSA_PALETTE['medium'], linestyle='--',
                linewidth=2, label=f'P95: {p95:.2f}')
    ax4.set_title('Distribución de Varianza por Gen', fontweight='bold')
    ax4.set_xlabel('Varianza')
    ax4.set_ylabel('Número de Genes')
    ax4.legend()
    ax4.grid(True)

    # --- 5. Expresión media por clase (top 20 genes más variables) ---
    ax5 = fig.add_subplot(gs[1, 1:3])
    top_genes = varianzas.nlargest(20).index
    media_por_clase = pd.DataFrame()
    for clase, color in zip(clases, cancer_cols):
        mask = y == clase
        medias = X.loc[mask, top_genes].mean()
        ax5.plot(range(len(top_genes)), medias.values, marker='o',
                 label=clase, color=color, linewidth=2, markersize=5)

    ax5.set_xticks(range(len(top_genes)))
    ax5.set_xticklabels([g.replace('gene_', 'g') for g in top_genes],
                        rotation=45, ha='right', fontsize=8)
    ax5.set_title('Expresión Media por Clase — Top 20 Genes más Variables', fontweight='bold')
    ax5.set_xlabel('Gen')
    ax5.set_ylabel('Expresión Media')
    ax5.legend(loc='upper right', ncol=3)
    ax5.grid(True)

    fig.suptitle(f'Análisis Exploratorio de Datos',
                 fontsize=18, fontweight='bold', color='#8B0057', y=1.01)

    plt.savefig('eda_overview.png', dpi=150, bbox_inches='tight',
                facecolor='#FFF0F5')
    plt.show()

    # --- Estadísticas descriptivas ---
    print('\n' + '='*60)
    print('ESTADÍSTICAS DESCRIPTIVAS DEL DATASET')
    print('='*60)
    print(f'  Muestras (N):          {X.shape[0]:,}')
    print(f'  Características (D):    {X.shape[1]:,}')
    print(f'  Ratio D/N:             {X.shape[1]/X.shape[0]:.1f}x (alta dimensionalidad)')
    print(f'  Valores nulos:         {X.isnull().sum().sum():,}')
    print(f'  Genes con var=0:       {(X.var()==0).sum():,}')
    print(f'  Rango de valores:      [{X.values.min():.3f}, {X.values.max():.3f}]')
    print(f'  Media global:          {X.values.mean():.4f}')
    print(f'  Desv. estándar global: {X.values.std():.4f}')
    print('\n  Distribución por clase:')
    for clase in clases:
        n = (y == clase).sum()
        pct = n / len(y) * 100
        print(f'    {clase}: {n:3d} muestras ({pct:.1f}%)')
    print('='*60)


def aplicar_lda(X, y, y_encoded, label_encoder, verbose=True):
    """FUNCIÓN: Análisis Discriminante Lineal (LDA) — SIMPLIFICADA"""

    clases = label_encoder.classes_
    max_lda_components_possible = min(len(clases) - 1, X.shape[1])
    n_components_lda = max_lda_components_possible

    if n_components_lda == 0:
        if verbose:
            print(f'\nLDA — No se puede aplicar.')
        return None, None

    lda = LDA(n_components=n_components_lda)
    X_lda = lda.fit_transform(X, y_encoded)

    var_lda = lda.explained_variance_ratio_ * 100

    # --- Visualización (SOLO PROYECCIÓN) ---
    plt.figure(figsize=(8, 6))
    plt.gca().set_facecolor('#FFF8FB')

    if n_components_lda >= 2:
        for i, clase in enumerate(clases):
            mask = y_encoded == i
            color = CANCER_COLORS.get(clase, ROSA_COLORS[i])
            plt.scatter(X_lda[mask, 0], X_lda[mask, 1],
                        c=color, label=clase, alpha=0.8, s=50,
                        edgecolors='white', linewidth=0.5)

        plt.xlabel(f'LD1 ({var_lda[0]:.1f}%)')
        plt.ylabel(f'LD2 ({var_lda[1]:.1f}%)')
        plt.title('Proyección LDA — LD1 vs LD2', fontweight='bold')
        plt.legend()

    elif n_components_lda == 1:
        for i, clase in enumerate(clases):
            mask = y_encoded == i
            color = CANCER_COLORS.get(clase, ROSA_COLORS[i])
            sns.kdeplot(x=X_lda[mask, 0], color=color,
                        label=clase, fill=True, alpha=0.6)

        plt.xlabel(f'LD1 ({var_lda[0]:.1f}%)')
        plt.ylabel('Densidad')
        plt.title('Distribución LDA ', fontweight='bold')
        plt.legend()

    plt.grid(True)
    plt.tight_layout()
    plt.savefig('lda_projection.png', dpi=150, bbox_inches='tight')
    plt.show()

    if verbose:
        print(f'\nLDA — Resumen:')
        print(f'   Componentes: {n_components_lda}')
        print(f'   LDA maximiza separación entre clases (no varianza total)')

    return X_lda, lda


def visualizar_tsne(X, y_encoded, label_encoder, perplexity=30, n_iter=1000, verbose=True):
    """
    t-SNE para explorar la estructura no lineal en 2D.

    Nota: t-SNE es una técnica de VISUALIZACIÓN, no de reducción
    para modelos downstream. No preserva distancias globales.
    Se aplica sobre PCA (pre-reducción recomendada).
    """
    clases = label_encoder.classes_

    if verbose:
        print(f'Calculando t-SNE (perplexity={perplexity}, iter={n_iter})...')

    t0 = time.time()
    # Changed init='pca' to init='random' because X_pca (input X) has only 1 feature,
    # which makes PCA initialization to 2 components impossible.
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                random_state=42, learning_rate='auto', init='random')
    X_tsne = tsne.fit_transform(X)

    if verbose:
        print(f'   Completado en {time.time()-t0:.1f}s | KL divergence: {tsne.kl_divergence_:.4f}')

    # --- Figura ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('#FFF0F5')

    # t-SNE coloreado por clase
    ax = axes[0]
    for i, clase in enumerate(clases):
        mask = y_encoded == i
        color = CANCER_COLORS.get(clase, ROSA_COLORS[i])
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=color, label=clase, alpha=0.8, s=55,
                   edgecolors='white', linewidth=0.4)
    ax.set_title('t-SNE — Estructura Local del Espacio coloreado por tipo de cáncer',
                 fontweight='bold')
    ax.set_xlabel('t-SNE Dimensión 1')
    ax.set_ylabel('t-SNE Dimensión 2')
    ax.legend(markerscale=1.5, loc='best')
    ax.grid(True)

    # Densidad por clase (KDE)
    ax = axes[1]
    for i, clase in enumerate(clases):
        mask = y_encoded == i
        color = CANCER_COLORS.get(clase, ROSA_COLORS[i])
        try:
            sns.kdeplot(x=X_tsne[mask, 0], y=X_tsne[mask, 1],
                       ax=ax, color=color, label=clase,
                       levels=4, linewidths=1.5, alpha=0.8)
        except Exception:
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                      c=color, alpha=0.5, s=30)
    ax.set_title('t-SNE — Densidad de Distribución por Clase',
                 fontweight='bold')
    ax.set_xlabel('t-SNE Dimensión 1')
    ax.set_ylabel('t-SNE Dimensión 2')
    ax.legend(loc='best')
    ax.grid(True)

    plt.suptitle('t-SNE — Visualización',
                 fontsize=16, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('tsne_analysis.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    return X_tsne


def visualizar_resultados_clasificacion(resultados, y_test, label_encoder, mejor):
    """
    Genera visualizaciones exhaustivas:
    - Comparativa de métricas entre modelos
    - Boxplots de validación cruzada
    - Matrices de confusión del mejor modelo
    - Reporte de clasificación detallado
    """
    clases = label_encoder.classes_
    nombres = list(resultados.keys())

    # ── FIGURA 1: Comparativa de métricas ──
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.patch.set_facecolor('#FFF0F5')

    # Accuracy: CV vs Test
    ax = axes[0]
    x_pos = np.arange(len(nombres))
    cv_means = [resultados[n]['cv_mean'] for n in nombres]
    cv_stds = [resultados[n]['cv_std'] for n in nombres]
    test_accs = [resultados[n]['acc_test'] for n in nombres]

    bars1 = ax.bar(x_pos - 0.2, cv_means, 0.35, label='CV Train (k=10)',
                    color=ROSA_PALETTE['medium'], alpha=0.9, edgecolor='white')
    ax.errorbar(x_pos - 0.2, cv_means, yerr=cv_stds, fmt='none',
                color='#4A0030', capsize=4, linewidth=1.5)
    bars2 = ax.bar(x_pos + 0.2, test_accs, 0.35, label='Test (30%)',
                    color=ROSA_PALETTE['dark'], alpha=0.9, edgecolor='white')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' ', '\n') for n in nombres], fontsize=8)
    ax.set_title('Accuracy: CV vs Test', fontweight='bold')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, axis='y')
    for b in bars2:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                f'{b.get_height():.3f}', ha='center', fontsize=7, color='#4A0030')

    # F1-Macro
    ax = axes[1]
    f1_scores = [resultados[n]['f1_macro'] for n in nombres]
    colors_f1 = [ROSA_PALETTE['main'] if n == mejor else ROSA_PALETTE['pale'] for n in nombres]
    bars = ax.bar(nombres, f1_scores, color=colors_f1, edgecolor='white', linewidth=1.5)
    ax.set_xticklabels([n.replace(' ', '\n') for n in nombres], fontsize=8)
    ax.set_title('F1-Score Macro (Test)', fontweight='bold')
    ax.set_ylabel('F1-Macro')
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y')
    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', fontsize=8.5, fontweight='bold', color='#4A0030')

    # AUC-OvR
    ax = axes[2]
    aucs = [resultados[n]['auc_ovr'] for n in nombres]
    colors_auc = [ROSA_PALETTE['deep'] if n == mejor else ROSA_PALETTE['light'] for n in nombres]
    bars = ax.bar(nombres, aucs, color=colors_auc, edgecolor='white', linewidth=1.5)
    ax.set_xticklabels([n.replace(' ', '\n') for n in nombres], fontsize=8)
    ax.set_title('AUC-ROC (OvR Multiclase)', fontweight='bold')
    ax.set_ylabel('AUC-ROC')
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y')
    for bar, val in zip(bars, aucs):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', fontsize=8.5, fontweight='bold', color='#4A0030')

    plt.suptitle('Fase 3 — Comparativa de Clasificadores Supervisados',
                 fontsize=16, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('clasificadores_comparativa.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    #  FIGURA 2: Boxplots CV
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#FFF0F5')

    cv_data = [resultados[n]['cv_scores'] for n in nombres]
    bp = ax.boxplot(cv_data, labels=[n.replace(' ', '\n') for n in nombres],
                    patch_artist=True, notch=True, vert=True,
                    medianprops=dict(color='#4A0030', linewidth=2.5))
    for patch, color in zip(bp['boxes'], ROSA_COLORS[:len(nombres)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    for whisker in bp['whiskers']:
        whisker.set(color=ROSA_PALETTE['dark'], linewidth=1.5)
    for cap in bp['caps']:
        cap.set(color=ROSA_PALETTE['dark'], linewidth=2)
    for flier in bp['fliers']:
        flier.set(marker='o', color=ROSA_PALETTE['main'], alpha=0.7, markersize=5)

    ax.set_title(f'Distribución de Accuracy — Validación Cruzada (k=10 Folds)\n'
                 f'Cada caja = distribución sobre 10 particiones',
                 fontweight='bold', fontsize=13)
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig('cv_boxplots.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    #  FIGURA 3: Matriz de confusión del mejor modelo
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#FFF0F5')

    y_pred_best = resultados[mejor]['y_pred']
    cm = confusion_matrix(y_test, y_pred_best)

    # Conteos absolutos
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu',
                xticklabels=clases, yticklabels=clases, ax=ax,
                linewidths=1, linecolor='white',
                cbar_kws={'shrink': 0.8})
    ax.set_title(f'Matriz de Confusión — {mejor}\n(Conteos Absolutos)',
                 fontweight='bold')
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')

    # Normalizada por fila (recall por clase)
    ax = axes[1]
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='RdPu',
                xticklabels=clases, yticklabels=clases, ax=ax,
                linewidths=1, linecolor='white', vmin=0, vmax=1,
                cbar_kws={'shrink': 0.8})
    ax.set_title(f'Matriz de Confusión — {mejor}\n(Recall por Clase)',
                 fontweight='bold')
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')

    plt.suptitle(f'Análisis del Mejor Clasificador: {mejor}',
                 fontsize=15, fontweight='bold', color='#8B0057', y=1.02)
    plt.tight_layout()
    plt.savefig('confusion_matrix_best.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()

    # Reporte de clasificación
    print('\n' + '='*65)
    print(f'REPORTE DETALLADO — {mejor}')
    print('='*65)
    print(classification_report(y_test, y_pred_best, target_names=clases))
    print('='*65)
