"""
Preprocesamiento reutilizable en entrenamiento y en servicio.

[v2-evolucion] Funciones trasladadas sin cambios desde
04_modelos_predictivos/preprocesamiento.py, que ahora las importa desde aquí.
El diagnóstico de asimetría (decidir_variables_a_transformar) se queda en
preprocesamiento.py porque solo se usa al entrenar: en servicio se aplica la
lista de variables ya decidida y guardada junto al modelo.
"""
import numpy as np
import pandas as pd

from .config import PERFIL_CATEGORIAS


def codificar_perfil_onehot(df):
    """Codifica la variable categórica nominal 'perfil' (junior / medio /
    senior / freelance) mediante one-hot encoding con drop_first=True.
    Las categorías son fijas, por lo que el resultado es el mismo con un
    único usuario (servicio) o con todo el dataset (entrenamiento).
    Devuelve el DataFrame con las columnas dummy y la lista de sus nombres."""
    dummies = pd.get_dummies(
        df['perfil'].astype(pd.CategoricalDtype(categories=PERFIL_CATEGORIAS)),
        prefix='perfil', drop_first=True, dtype=float
    )
    df = pd.concat([df, dummies], axis=1)
    return df, list(dummies.columns)


def aplicar_log_transform(df, columnas_a_transformar):
    """Aplica log1p a las columnas indicadas y a sus variantes *_lag1 y
    *_roll3, si existen. Devuelve el DataFrame con las columnas '_log' y la
    lista de columnas creadas."""
    nuevas_columnas = []
    for base in columnas_a_transformar:
        candidatas = [base] + [f'{base}_lag1', f'{base}_roll3']
        for col in candidatas:
            if col in df.columns:
                nueva = f'{col}_log'
                df[nueva] = np.log1p(df[col].clip(lower=0))
                nuevas_columnas.append(nueva)
    return df, nuevas_columnas
