"""
Perfil comportamental por usuario para la segmentación K-Means.

[v2-evolucion] Función trasladada desde 04_modelos_predictivos/
segmentacion_usuarios.py. Único cambio: los límites de winsorización de la
tasa de ahorro (percentiles 1 y 99) se pueden pasar como parámetro. Al
entrenar se calculan sobre todos los usuarios (comportamiento original) y se
guardan con el modelo; en servicio se reutilizan, porque con un solo usuario
no se pueden calcular percentiles.
"""
import numpy as np
import pandas as pd

CATEGORIAS_SEGMENTACION = ['vivienda', 'alimentacion', 'transporte', 'ocio', 'otros']

# Variables con las que se forman los segmentos: exclusivamente
# comportamentales (tasa de ahorro, estabilidad y composición del gasto).
FEATURES_CLUSTERING = (['tasa_ahorro_media_w', 'volatilidad_ahorro']
                       + [f'pct_gasto_{c}' for c in CATEGORIAS_SEGMENTACION])


def construir_perfil_usuario(df, df_obs=None, limites_winsor=None):
    """Agrega el dataset mensual (fila = usuario-mes) a un perfil
    comportamental estable por usuario (fila = usuario).

    df_obs: gasto observado antes de la imputación del gasto estructural
    (06b); si se proporciona, la composición del gasto se calcula sobre él.
    limites_winsor: (p1, p99) de la tasa de ahorro media; si es None se
    calculan sobre los usuarios de df. Los límites usados quedan en
    perfil.attrs['limites_winsor']."""
    g = df.groupby('user_id')

    perfil = pd.DataFrame({
        'ingreso_medio': g['salario'].mean(),
        'ahorro_medio': g['ahorro'].mean(),
        'tasa_ahorro_media': g['tasa_ahorro_pct'].mean(),
        'ahorro_std': g['ahorro'].std().fillna(0),
        'edad': g['edad'].first(),
        'perfil': g['perfil'].first(),
        'n_meses_observados': g['ahorro'].count(),
    })

    # Volatilidad normalizada (coeficiente de variación del ahorro
    # respecto al ingreso medio del propio usuario).
    perfil['volatilidad_ahorro'] = (perfil['ahorro_std'] /
                                    perfil['ingreso_medio'].replace(0, np.nan)).fillna(0)

    # Composición del gasto sobre el gasto OBSERVADO (no imputado).
    go = df_obs.groupby('user_id') if df_obs is not None else g
    gasto_total_medio = go['gasto_total'].mean()
    for cat in CATEGORIAS_SEGMENTACION:
        perfil[f'pct_gasto_{cat}'] = (go[cat].mean() / gasto_total_medio.replace(0, np.nan)).reindex(perfil.index).fillna(0)

    # Tasa de ahorro media winsorizada (percentiles 1 y 99).
    if limites_winsor is None:
        lo, hi = perfil['tasa_ahorro_media'].quantile([0.01, 0.99])
    else:
        lo, hi = limites_winsor
    perfil['tasa_ahorro_media_w'] = perfil['tasa_ahorro_media'].clip(lo, hi)

    perfil = perfil.reset_index()
    perfil.attrs['limites_winsor'] = (float(lo), float(hi))
    return perfil
