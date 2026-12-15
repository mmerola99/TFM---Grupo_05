"""
Ingeniería de variables temporales (anti-leakage) y fila de proyección T+1.

[v2-evolucion] Funciones trasladadas desde 04_modelos_predictivos/
modelos_predictivos.py. Único cambio: build_lag_features() recibe como
parámetro la lista de variables a transformar con log1p. Al entrenar, esa
lista la decide el diagnóstico de asimetría (preprocesamiento.py); en
servicio se usa la lista guardada con el modelo, de modo que un usuario
nuevo recibe exactamente la misma transformación que los datos de
entrenamiento.
"""
import numpy as np
import pandas as pd

from .config import CATEGORIAS, PERFIL_ONEHOT_COLS
from .preprocesamiento import aplicar_log_transform

# Categorías con varianza en el dataset Tink: 'salud' y 'educacion' tienen
# desviación estándar 0 en los datos observados y no se usan como predictores.
CATEGORIAS_CON_VARIANZA = [c for c in CATEGORIAS if c not in ('salud', 'educacion')]


def build_lag_features(df, variables_a_transformar):
    """Construye, para cada usuario y cada mes t, un vector de predictores
    basado exclusivamente en los meses t-1, t-2 y t-3, de modo que ningún
    predictor del mes t pueda reconstruir algebraicamente el ahorro de ese
    mismo mes (ahorro = salario - gasto_total).

    Predictores: edad, perfil (one-hot), IPC rezagado, 3 rezagos y media
    móvil del ahorro, rezago y media móvil (log1p) de salario y gasto total,
    y rezago del gasto por categoría con varianza.

    variables_a_transformar: lista de variables monetarias a las que se
    aplica log1p (p. ej. ['salario', 'gasto_total']).
    Devuelve (df_con_rezagos, feature_cols)."""
    df = df.copy()
    g = df.groupby('user_id')

    # IPC rezagado (variable macro exógena, no depende del usuario)
    df['ipc_lag1'] = g['ipc_mensual'].shift(1)

    # Ahorro: 3 rezagos individuales + media móvil de los 3 meses previos
    for lag in (1, 2, 3):
        df[f'ahorro_lag{lag}'] = g['ahorro'].shift(lag)
    df['ahorro_roll3'] = g['ahorro'].transform(lambda s: s.shift(1).rolling(3).mean())

    # Salario y gasto total: nivel reciente + tendencia (media móvil)
    df['salario_lag1'] = g['salario'].shift(1)
    df['salario_roll3'] = g['salario'].transform(lambda s: s.shift(1).rolling(3).mean())
    df['gasto_total_lag1'] = g['gasto_total'].shift(1)
    df['gasto_total_roll3'] = g['gasto_total'].transform(lambda s: s.shift(1).rolling(3).mean())

    # Transformación logarítmica de las variables indicadas y de sus
    # rezagos/medias móviles ya construidos arriba.
    df, _ = aplicar_log_transform(df, variables_a_transformar)

    # Categorías de gasto: patrón reciente (un rezago)
    for cat in CATEGORIAS:
        df[f'{cat}_lag1'] = g[cat].shift(1)

    feature_cols = (
        ['edad'] + PERFIL_ONEHOT_COLS +
        ['ipc_lag1',
         'ahorro_lag1', 'ahorro_lag2', 'ahorro_lag3', 'ahorro_roll3',
         'salario_lag1_log', 'salario_roll3_log',
         'gasto_total_lag1_log', 'gasto_total_roll3_log']
        + [f'{cat}_lag1' for cat in CATEGORIAS_CON_VARIANZA]
    )

    return df, feature_cols


def construir_fila_futura(df_raw):
    """Construye, para cada usuario, una fila 'virtual' del mes siguiente
    al último mes disponible (T+1), con las variables de resultado a NaN.
    Al calcular los rezagos, esa fila hereda como lag1 los valores reales
    del mes T, como lag2 los de T-1, etc.
    Requiere la columna 'fecha_dt' (datetime)."""
    ultima_fila = (df_raw.sort_values(['user_id', 'fecha_dt'])
                   .groupby('user_id').tail(1).copy())
    ultima_fila['fecha_dt'] = ultima_fila['fecha_dt'] + pd.DateOffset(months=1)
    ultima_fila['fecha'] = ultima_fila['fecha_dt'].dt.strftime('%Y-%m')

    columnas_resultado = (['ahorro', 'salario', 'gasto_total',
                           'tasa_ahorro_pct', 'perfil_ahorro', 'ipc_mensual']
                          + CATEGORIAS)
    for col in columnas_resultado:
        ultima_fila[col] = np.nan

    ultima_fila['es_pronostico'] = True
    return ultima_fila


def separar_reales_y_pronostico(df_con_lags, feature_cols):
    """Separa los meses reales con histórico suficiente (entrenables) de la
    fila T+1 de cada usuario (proyección). Devuelve (df_entrenable,
    df_pronostico)."""
    es_pronostico = df_con_lags.get('es_pronostico', False)
    if not isinstance(es_pronostico, pd.Series):
        es_pronostico = pd.Series(False, index=df_con_lags.index)
    es_pronostico = es_pronostico.fillna(False).astype(bool)

    df_pronostico = df_con_lags.loc[es_pronostico].dropna(subset=feature_cols).reset_index(drop=True)
    df_entrenable = (df_con_lags.loc[~es_pronostico]
                     .dropna(subset=feature_cols)
                     .reset_index(drop=True))
    return df_entrenable, df_pronostico


def preparar_historial(df):
    """[v2-evolucion] Prepara un histórico usuario-mes (uno o varios usuarios)
    con el mismo tratamiento que cargar_dataset() del entrenamiento:
    codificación one-hot de 'perfil', fecha como datetime y orden por
    usuario y fecha. Pensado para el servicio ms-ai-coach."""
    from .preprocesamiento import codificar_perfil_onehot
    df, _ = codificar_perfil_onehot(df)
    df['fecha_dt'] = pd.to_datetime(df['fecha'], format='%Y-%m')
    return df.sort_values(['user_id', 'fecha_dt']).reset_index(drop=True)


def features_proyeccion(df_historial, variables_a_transformar):
    """[v2-evolucion] Devuelve, para cada usuario del histórico, la fila de
    proyección T+1 con sus predictores, exactamente como se construye en el
    Modelo 1-bis del entrenamiento. Usuarios con menos de 3 meses de
    histórico no tienen fila (no se pueden proyectar)."""
    df = preparar_historial(df_historial)
    fila_futura = construir_fila_futura(df)
    df_ext = pd.concat([df, fila_futura], ignore_index=True, sort=False)
    df_lags, feature_cols = build_lag_features(df_ext, variables_a_transformar)
    _, df_pron = separar_reales_y_pronostico(df_lags, feature_cols)
    return df_pron, feature_cols
