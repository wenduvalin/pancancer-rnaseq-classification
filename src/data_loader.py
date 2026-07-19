"""
Dataset loading utilities.

Extracted verbatim (logic-wise) from Cell 4 of the original notebook, only
wrapped in a function and parameterized on the file paths (originally
hardcoded Google Colab paths, now `config.DATA_PATH` / `config.LABELS_PATH`
by default — see config.py).
"""
import pandas as pd

from . import config


def cargar_datos(ruta_data=config.DATA_PATH, ruta_labels=config.LABELS_PATH):
    """
    Carga la matriz de expresión génica (X) y las etiquetas (y).

    Reproduce exactamente la lógica de la Cell 4 del notebook original:
    lectura de los CSV, alineación de `y` al índice de `X`, e impresión
    del resumen de shapes, clases, distribución y ratio de dimensionalidad.

    Parámetros:
    -----------
    ruta_data   : str o Path — ruta al CSV de expresión génica (data.csv)
    ruta_labels : str o Path — ruta al CSV de etiquetas (labels.csv)

    Retorna:
    --------
    X : pd.DataFrame
    y : pd.Series
    """
    X = pd.read_csv(ruta_data, index_col=0)
    labels_df = pd.read_csv(ruta_labels, index_col=0)

    y = labels_df.iloc[:, 0]
    y = y.loc[X.index]

    # INFO
    print(f'   Shape de X: {X.shape}')
    print(f'   Shape de y: {y.shape}')
    print(f'   Clases: {sorted(y.unique())}')
    print(f'   Distribución: {y.value_counts().to_dict()}')

    # ANÁLISIS
    ratio = X.shape[1] / X.shape[0]

    print(f'\nDimensionalidad: D/N = {X.shape[1]}/{X.shape[0]} = {ratio:.1f}x')

    if ratio > 10:
        print('Alta dimensionalidad')
    elif ratio > 1:
        print('Dimensionalidad mayor que muestras')
    else:
        print('Régimen estable')

    return X, y
