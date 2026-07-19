"""
Unsupervised validation: optimal-k analysis, clustering algorithms
(K-Means, GMM, HCA), hierarchical dendrogram, and ARI-based comparison.

Extracted from the original notebook:
- `analizar_k_optimo`     <- Cell 23 (verbatim)
- `aplicar_clustering`    <- Cell 24 (verbatim; includes ARI computation)
- `visualizar_dendrograma`<- Cell 26 (verbatim)
- `resumen_ari`           <- Cell 28 (top-level script, wrapped in a
                              function; no logic changed — see note below)

Wrapping note (disclosed): Cell 28 was a top-level script cell (not a
function) that printed an ARI/Silhouette summary table with an
interpretation string per algorithm. It has been wrapped in a function
`resumen_ari(resultados_clustering)` whose body is the original cell code
verbatim, with the notebook global `resultados_clustering` turned into a
parameter. No statement or value was changed.
"""
import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

from .config import ROSA_PALETTE, CANCER_COLORS, ROSA_COLORS


def analizar_k_optimo(X, k_max=10):
    """
    Determina el número óptimo de clusters usando:
    1. Método del codo (máxima curvatura)
    2. Índice Silhouette
    """

    inercias, silhouettes = [], []
    k_range = range(2, k_max + 1)

    # Calcular métricas
    for k in k_range:
        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
            max_iter=300
        )

        labels = km.fit_predict(X)

        inercias.append(km.inertia_)

        sil = silhouette_score(
            X,
            labels,
            sample_size=min(500, len(labels))
        )

        silhouettes.append(sil)


    # Detectar codo

    inercias_np = np.array(inercias)

    # Segunda derivada discreta
    deriv2 = np.diff(inercias_np, 2)

    # Índice del codo
    elbow_idx = np.argmax(np.abs(deriv2)) + 2

    # k óptimo por codo
    n_true_clusters = list(k_range)[elbow_idx]

    # Mejor silhouette
    k_mejor_sil = list(k_range)[np.argmax(silhouettes)]

    # =========================
    # FIGURAS
    # =========================

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#FFF0F5')

    # -------------------------
    # Método del codo
    # -------------------------
    ax = axes[0]

    ax.plot(
        k_range,
        inercias,
        'o-',
        color=ROSA_PALETTE['dark'],
        linewidth=2.5,
        markersize=8,
        markerfacecolor=ROSA_PALETTE['main']
    )

    ax.fill_between(
        k_range,
        inercias,
        alpha=0.15,
        color=ROSA_PALETTE['medium']
    )

    ax.axvline(
        n_true_clusters,
        color=ROSA_PALETTE['deep'],
        linestyle='--',
        linewidth=2,
        label=f'Codo detectado: k={n_true_clusters}'
    )

    ax.set_title('Método del Codo', fontweight='bold')
    ax.set_xlabel('Número de Clusters (k)')
    ax.set_ylabel('Inercia (WCSS)')
    ax.legend()
    ax.grid(True)
    ax.set_xticks(list(k_range))

    # Silueta

    ax = axes[1]

    colors_sil = [
        ROSA_PALETTE['main'] if k == k_mejor_sil
        else ROSA_PALETTE['light']
        for k in k_range
    ]

    bars = ax.bar(
        k_range,
        silhouettes,
        color=colors_sil,
        edgecolor='white',
        linewidth=1
    )

    for bar, val in zip(bars, silhouettes):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f'{val:.3f}',
            ha='center',
            fontsize=8.5,
            color='#4A0030'
        )

    ax.axvline(
        k_mejor_sil,
        color=ROSA_PALETTE['deep'],
        linestyle='--',
        linewidth=2,
        label=f'Mejor silhouette: k={k_mejor_sil}'
    )

    ax.set_title('Índice Silhouette por k', fontweight='bold')
    ax.set_xlabel('Número de Clusters (k)')
    ax.set_ylabel('Silhouette Score')
    ax.legend()
    ax.grid(True, axis='y')
    ax.set_xticks(list(k_range))

    # -------------------------
    # Layout final
    # -------------------------

    plt.suptitle(
        'Análisis de k Óptimo para Clustering',
        fontsize=15,
        fontweight='bold',
        color='#8B0057',
        y=1.02
    )

    plt.tight_layout()

    plt.savefig(
        'k_optimo.png',
        dpi=150,
        bbox_inches='tight',
        facecolor='#FFF0F5'
    )

    plt.show()

    # =========================
    # Resultados
    # =========================

    print(f'k  por método del codo: {n_true_clusters}')
    print(f'Mejor k según silueta: {k_mejor_sil} (score={max(silhouettes):.4f})')

    return n_true_clusters, k_mejor_sil, inercias, silhouettes


def aplicar_clustering(X, y_encoded, label_encoder, n_clusters=5, verbose=True):
    """
    Aplica y compara múltiples algoritmos de clustering.
    Evalúa con Adjusted Rand Index (ARI) contra etiquetas reales.

    Algoritmos:
    - K-Means: particional, minimiza WCSS
    - GMM:     probabilístico, asignación blanda
    - HCA:     jerárquico aglomerativo (Ward)

    Métricas:
    - ARI: compara clusters vs etiquetas reales (1=perfecto, 0=aleatorio)
    - Silhouette: cohesión interna de clusters
    """

    clases = label_encoder.classes_

    # Ajustar algoritmos
    print(f'Ajustando {len(["K-Means", "GMM", "HCA (Ward)"])} algoritmos de clustering (k={n_clusters})...')

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=20,
        max_iter=500
    )

    labels_km = kmeans.fit_predict(X)

    gmm = GaussianMixture(
        n_components=n_clusters,
        random_state=42,
        covariance_type='full',
        n_init=5,
        max_iter=200
    )

    labels_gmm = gmm.fit_predict(X)

    hca = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage='ward'
    )

    labels_hca = hca.fit_predict(X)

    algoritmos_labels = {
        'K-Means': labels_km,
        'GMM': labels_gmm,
        'HCA': labels_hca
    }

    # --- Métricas ---
    resultados = {}

    for nombre, labels in algoritmos_labels.items():

        ari = adjusted_rand_score(y_encoded, labels)

        sil = silhouette_score(
            X,
            labels,
            sample_size=min(500, len(labels))
        )

        resultados[nombre] = {
            'ARI': ari,
            'Silhouette': sil,
            'Labels': np.asarray(labels, dtype=int)
        }

        print(f'   {nombre:<12s}  ARI={ari:.4f} | Silhouette={sil:.4f}')

    mejor = max(resultados, key=lambda x: resultados[x]['ARI'])

    print(f'\nMejor algoritmo por ARI: {mejor} '
          f'(ARI={resultados[mejor]["ARI"]:.4f})')

    # --- FIGURA: Proyecciones de clustering ---

    can_plot_2d = X.shape[1] >= 2

    fig = plt.figure(figsize=(20, 10))
    fig.patch.set_facecolor('#FFF0F5')

    gs = GridSpec(
        2,
        4,
        figure=fig,
        hspace=0.4,
        wspace=0.3
    )

    # Ground Truth

    ax_gt = fig.add_subplot(gs[0, 0])

    if can_plot_2d:

        for i, clase in enumerate(clases):

            mask = y_encoded == i

            color = CANCER_COLORS.get(clase, ROSA_COLORS[i])

            ax_gt.scatter(
                X[mask, 0],
                X[mask, 1],
                c=color,
                label=clase,
                alpha=0.8,
                s=30,
                edgecolors='white',
                lw=0.3
            )

        ax_gt.set_xlabel('Componente 1')
        ax_gt.set_ylabel('Componente 2')

        ax_gt.legend(
            markerscale=1.2,
            fontsize=8,
            loc='best'
        )

    else:

        for i, clase in enumerate(clases):

            mask = y_encoded == i

            color = CANCER_COLORS.get(clase, ROSA_COLORS[i])

            sns.kdeplot(
                x=X[mask, 0],
                color=color,
                label=clase,
                fill=True,
                alpha=0.6,
                ax=ax_gt,
                linewidth=1.5
            )

        ax_gt.set_xlabel('Componente 1')
        ax_gt.set_ylabel('Densidad')
        ax_gt.legend()

    ax_gt.set_title(
        'Etiquetas Reales\n',
        fontweight='bold',
        fontsize=10
    )

    ax_gt.grid(True)

    # Clustering

    cmap_cluster = LinearSegmentedColormap.from_list(
        'clusters',
        ['#FFB6C1', '#FF69B4', '#FF1493', '#C71585', '#8B0057']
    )

    for col_idx, (nombre, res) in enumerate(resultados.items()):

        ax = fig.add_subplot(gs[0, col_idx + 1])

        if can_plot_2d:

            scatter = ax.scatter(
                X[:, 0],
                X[:, 1],
                c=res['Labels'],
                cmap=cmap_cluster,
                alpha=0.8,
                s=30,
                edgecolors='white',
                linewidth=0.3
            )

            ax.set_xlabel('Componente 1')
            ax.set_ylabel('Componente 2')

            plt.colorbar(
                scatter,
                ax=ax,
                shrink=0.7,
                label='Cluster'
            )

        else:

            for cluster_label in range(n_clusters):

                current_labels = res['Labels']

                mask = current_labels == cluster_label

                if np.sum(mask) > 0:

                    color_val = cmap_cluster(
                        cluster_label / (n_clusters - 1.0 if n_clusters > 1 else 1.0)
                    )

                    sns.kdeplot(
                        x=X[mask, 0],
                        color=color_val,
                        label=f'Cluster {cluster_label}',
                        fill=True,
                        alpha=0.6,
                        ax=ax,
                        linewidth=1.5
                    )

            ax.set_xlabel('Componente 1')
            ax.set_ylabel('Densidad')
            ax.legend()

        ax.set_title(
            f'{nombre}\nARI={res["ARI"]:.4f} | '
            f'Sil={res["Silhouette"]:.4f}',
            fontweight='bold',
            fontsize=10
        )

        ax.grid(True)

    # Matrices Cluster vs Clase


    for col_idx, (nombre, res) in enumerate(resultados.items()):

        ax = fig.add_subplot(gs[1, col_idx + 1])

        ct = pd.crosstab(
            pd.Categorical(
                res['Labels'],
                categories=range(n_clusters)
            ),

            pd.Categorical(
                y_encoded,
                categories=range(len(clases))
            )
        )

        ct.columns = clases
        ct.index.name = 'Cluster'

        sns.heatmap(
            ct,
            ax=ax,
            cmap='RdPu',
            annot=True,
            fmt='d',
            linewidths=0.5,
            linecolor='white',
            cbar_kws={'shrink': 0.7}
        )

        ax.set_title(
            f'{nombre}\nCluster vs Clase Real',
            fontweight='bold',
            fontsize=10
        )

        ax.set_xlabel('Tipo de Cáncer')
        ax.set_ylabel('Cluster')

    # Comparación de métricas

    ax_ari = fig.add_subplot(gs[1, 0])

    nombres = list(resultados.keys())

    aris = [resultados[n]['ARI'] for n in nombres]

    sils = [resultados[n]['Silhouette'] for n in nombres]

    x_pos = np.arange(len(nombres))

    bars = ax_ari.bar(
        x_pos - 0.2,
        aris,
        0.35,
        label='ARI',
        color=ROSA_PALETTE['main'],
        alpha=0.9,
        edgecolor='white'
    )

    bars2 = ax_ari.bar(
        x_pos + 0.2,
        sils,
        0.35,
        label='Silhouette',
        color=ROSA_PALETTE['dark'],
        alpha=0.9,
        edgecolor='white'
    )

    ax_ari.set_xticks(x_pos)

    ax_ari.set_xticklabels(
        [n.replace(' ', '\n') for n in nombres],
        fontsize=9
    )

    ax_ari.set_title(
        'Comparación de Métricas\nARI vs Silhouette',
        fontweight='bold',
        fontsize=10
    )

    ax_ari.set_ylabel('Score')

    ax_ari.set_ylim(0, 1.05)

    ax_ari.legend()

    ax_ari.grid(True, axis='y')

    ax_ari.axhline(
        0,
        color='gray',
        linestyle='-',
        linewidth=0.8
    )

    for bar in bars:

        ax_ari.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01,
            f'{bar.get_height():.3f}',
            ha='center',
            fontsize=8,
            color='#4A0030'
        )

    plt.suptitle(
        'Fase 2 — Validación No Supervisada: Clustering',
        fontsize=17,
        fontweight='bold',
        color='#8B0057',
        y=1.01
    )

    plt.savefig(
        'clustering_results.png',
        dpi=150,
        bbox_inches='tight',
        facecolor='#FFF0F5'
    )

    plt.show()

    return resultados, mejor


def visualizar_dendrograma(X, y, max_samples=300):
    """
    Dendrograma jerárquico con coloreado por clase real.
    Permite ver si la estructura jerárquica recupera los tipos de cáncer.
    """
    # Submuestrear para visualización
    if X.shape[0] > max_samples:
        idx_sample = np.random.RandomState(42).choice(X.shape[0], max_samples, replace=False)
        X_sub = X[idx_sample]
        y_sub = np.array(y)[idx_sample]
    else:
        X_sub, y_sub = X, np.array(y)

    # Calcular linkage
    Z = linkage(X_sub, method='ward', metric='euclidean')

    # Color por clase
    class_to_color = CANCER_COLORS
    leaf_colors = [class_to_color.get(c, '#FF69B4') for c in y_sub]

    fig, ax = plt.subplots(figsize=(20, 7))
    fig.patch.set_facecolor('#FFF0F5')
    ax.set_facecolor('#FFF8FB')

    dend = dendrogram(Z, ax=ax, no_labels=True,
                      color_threshold=0.7 * max(Z[:, 2]),
                      above_threshold_color=ROSA_PALETTE['pale'],
                      leaf_font_size=6)

    # Colorear hojas según clase real
    xl = ax.get_xticklabels()
    for tick, leaf_idx in zip(ax.get_xticklabels(), dend['leaves']):
        pass  # Etiquetas vacías para limpieza

    # Leyenda
    handles = [mpatches.Patch(color=v, label=k) for k, v in CANCER_COLORS.items()]
    ax.legend(handles=handles, loc='upper right', fontsize=10,
              title='Tipo de Cáncer', title_fontsize=10)

    ax.set_title(f'Dendrograma Jerárquico (Ward Linkage)\n'
                 f'n={len(X_sub)} muestras | Distancia Euclidiana',
                 fontweight='bold', fontsize=14, color='#8B0057')
    ax.set_xlabel('Muestras (Pacientes)', fontsize=11)
    ax.set_ylabel('Distancia (Ward)', fontsize=11)
    ax.grid(True, axis='y', alpha=0.4)

    plt.tight_layout()
    plt.savefig('dendrograma.png', dpi=150, bbox_inches='tight', facecolor='#FFF0F5')
    plt.show()


def resumen_ari(resultados_clustering, X_reducido):
    """
    Imprime la tabla resumen ARI/Silhouette por algoritmo con interpretación.

    Extraído verbatim de la Cell 28 del notebook original (código de script
    de nivel superior, aquí envuelto en una función).
    """
    print(f'\n  Espacio usado: {X_reducido.shape[1]} componentes principales')
    print(f'  Número de clusters: 5')
    print()
    print(f'  {"Algoritmo":<15} {"ARI":>8} {"Silhouette":>12} {"Interpretación"}')
    print('  ' + '-'*65)
    for nombre, res in resultados_clustering.items():
        ari = res['ARI']
        sil = res['Silhouette']
        if ari > 0.8:
            interp = 'Excelente: recupera bien los tipos de cáncer'
        elif ari > 0.5:
            interp = 'Bueno: agrupa con coherencia biológica'
        elif ari > 0.2:
            interp = 'Moderado: estructura parcial'
        else:
            interp = 'Bajo — no recupera estructura real'
        print(f'  {nombre:<15} {ari:>8.4f} {sil:>12.4f}  {interp}')
