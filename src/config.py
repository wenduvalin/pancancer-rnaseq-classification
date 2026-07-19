"""
Project-wide constants, paths and global parameters.

Extracted verbatim from the original notebook:
- Color palette / colormaps: Cell 3 ("Colores principales").
- matplotlib global style (`plt.rcParams.update`): Cell 3.
- Data paths: Cell 4 (adapted from the original hardcoded Google Colab
  paths to local repository paths — see `DATA_PATH` / `LABELS_PATH` below).
- `random_state=42`: used throughout the notebook every time a stochastic
  algorithm is instantiated (PCA, KMeans, GMM, train_test_split,
  StratifiedKFold, classifiers, RandomizedSearchCV, etc.).

No algorithmic logic lives in this module — only constants and the single
global-style side effect (`plt.rcParams.update`) that the notebook performs
once, near the top, before any plotting happens.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# The original notebook read the data from hardcoded Google Colab paths:
#   /content/drive/MyDrive/Colab Notebooks/Sexto Semestre/.../data.csv
#   /content/drive/MyDrive/Colab Notebooks/Sexto Semestre/.../labels.csv
# These are replaced with local repository paths so the project runs
# outside of Colab. See data/README.md for download instructions. This is
# a path/location change only — it does not alter any algorithm, parameter
# or computation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "data.csv"
LABELS_PATH = DATA_DIR / "labels.csv"
IMAGES_DIR = PROJECT_ROOT / "images"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Colores principales (Cell 3, verbatim)
# ---------------------------------------------------------------------------
ROSA_PALETTE = {
    'deep':      '#8B0057',  # Rosa oscuro profundo
    'dark':      '#C71585',  # Rosa oscuro
    'main':      '#FF1493',  # Rosa principal (deep pink)
    'medium':    '#FF69B4',  # Hot pink
    'light':     '#FFB6C1',  # Light pink
    'pale':      '#FFD6E8',  # Pale pink
    'blush':     '#FFF0F5',  # Blush / Lavender blush
    'accent1':   '#DB7093',  # Pale violet red
    'accent2':   '#FF007F',  # Rose
    'contrast':  '#4A0030',  # Dark contrast
}

# Paleta para clases del dataset
CANCER_COLORS = {
    'BRCA': '#FF1493',  # Deep Pink
    'KIRC': '#C71585',  # Medium Violet Red
    'COAD': '#FF69B4',  # Hot Pink
    'LUAD': '#DB7093',  # Pale Violet Red
    'PRAD': '#8B0057',  # Dark Rose
}

# Lista de colores para gráficas generales
ROSA_COLORS = [ROSA_PALETTE['main'], ROSA_PALETTE['dark'],
               ROSA_PALETTE['medium'], ROSA_PALETTE['accent1'],
               ROSA_PALETTE['deep']]

# Colormaps personalizados
ROSA_CMAP = LinearSegmentedColormap.from_list(
    'rosa', ['#FFF0F5', '#FFB6C1', '#FF69B4', '#FF1493', '#C71585', '#8B0057']
)
ROSA_DIV_CMAP = LinearSegmentedColormap.from_list(
    'rosa_div', ['#4A0030', '#8B0057', '#C71585', '#FFFFFF', '#FF69B4', '#FFB6C1', '#FFF0F5']
)


def aplicar_estilo_matplotlib():
    """
    Aplica el estilo global de matplotlib usado en todo el notebook
    (Cell 3, primera mitad).

    Efecto secundario idéntico al original: modifica `plt.rcParams`
    globalmente para el proceso en ejecución.
    """
    plt.rcParams.update({
        'figure.facecolor':    '#FFF0F5',
        'axes.facecolor':      '#FFF8FB',
        'axes.edgecolor':      '#C71585',
        'axes.labelcolor':     '#4A0030',
        'axes.titlecolor':     '#8B0057',
        'xtick.color':         '#4A0030',
        'ytick.color':         '#4A0030',
        'grid.color':          '#FFD6E8',
        'grid.linestyle':      '--',
        'grid.alpha':          0.6,
        'font.family':         'DejaVu Sans',
        'axes.titlesize':      14,
        'axes.labelsize':      12,
        'legend.framealpha':   0.9,
        'legend.facecolor':    '#FFF0F5',
        'legend.edgecolor':    '#FF69B4',
    })

    print('🌸 Paleta de colores rosa configurada')
    print('   Colores disponibles:', list(ROSA_PALETTE.keys()))
