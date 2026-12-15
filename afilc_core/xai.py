"""
Explicabilidad local de un modelo lineal.

[v2-evolucion] Función trasladada sin cambios desde
04_modelos_predictivos/modelos_predictivos.py.
"""
import numpy as np
import pandas as pd


def explicacion_local(coef, intercept, x_std, feature_names, top_n=6):
    """Descompone una predicción individual en la contribución de cada
    variable: contribución_i = coeficiente_i * valor_estandarizado_i. La suma
    de las contribuciones más el intercepto reproduce la predicción.
    Devuelve (detalle_top_n, prediccion_reconstruida)."""
    contribuciones = coef * x_std
    orden = np.argsort(-np.abs(contribuciones))[:top_n]
    detalle = pd.DataFrame({
        'variable': np.array(feature_names)[orden],
        'contribucion': contribuciones[orden],
    })
    prediccion_reconstruida = contribuciones.sum() + intercept
    return detalle, prediccion_reconstruida
