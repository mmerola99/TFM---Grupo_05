"""
Capa prescriptiva: reglas de ajuste de gasto.

[v2-evolucion] Reglas trasladadas sin cambios desde
04_modelos_predictivos/modelos_predictivos.py. Único cambio: el umbral de
ahorro objetivo (mediana del perfil de ahorro, 10,52 % en el dataset
calibrado) se recibe como parámetro en lugar de leerse de una variable
global, para que el servicio use el umbral guardado con el modelo.

Reglas:
 1. Vivienda, salud y educación son gasto rígido (no se recomienda
    ajustarlas); alimentación y transporte, semi-flexibles; ocio y otros,
    flexibles.
 2. Si la tasa proyectada queda por debajo del umbral, la brecha es la
    diferencia entre el ahorro objetivo y el ahorro proyectado.
 3. Se ajustan primero las categorías cuya contribución local al Modelo 1
    más penaliza el ahorro, con un tope del 20 % (flexibles) o del 10 %
    (semi-flexibles) del gasto del último mes real.
"""
import numpy as np
import pandas as pd

FLEXIBILIDAD_CATEGORIAS = {
    'vivienda': 'rigida', 'salud': 'rigida', 'educacion': 'rigida',
    'alimentacion': 'semi_flexible', 'transporte': 'semi_flexible',
    'ocio': 'flexible', 'otros': 'flexible',
}
TOPE_REDUCCION = {'flexible': 0.20, 'semi_flexible': 0.10, 'rigida': 0.0}
CATEGORIAS_AJUSTABLES = [c for c, f in FLEXIBILIDAD_CATEGORIAS.items() if f != 'rigida']


def clasificar_perfil_ahorro(tasa, umbral_pct):
    """Esquema binario por mediana: 'ahorro_adecuado' si la tasa alcanza el
    umbral, 'ahorro_insuficiente' en caso contrario."""
    if pd.isna(tasa):
        return np.nan
    if tasa >= umbral_pct:
        return 'ahorro_adecuado'
    return 'ahorro_insuficiente'


def generar_recomendacion(fila_pronostico, x_std, coef, intercept, feature_names,
                          tasa_predicha, perfil_predicho, umbral_pct):
    """Traduce la proyección del Modelo 1-bis en una recomendación de ajuste
    de gasto por categoría. Devuelve un diccionario con la brecha, la parte
    cubierta y la lista de ajustes."""
    if perfil_predicho == 'ahorro_adecuado' or pd.isna(perfil_predicho):
        return {'requiere_ajuste': False, 'motivo': 'objetivo_ya_alcanzado', 'ajustes': []}

    objetivo_pct = umbral_pct
    salario_proxy_fila = fila_pronostico['salario_lag1']
    ahorro_objetivo = objetivo_pct / 100 * salario_proxy_fila
    ahorro_predicho_fila = tasa_predicha / 100 * salario_proxy_fila
    brecha = round(ahorro_objetivo - ahorro_predicho_fila, 2)
    if brecha <= 0:
        return {'requiere_ajuste': False, 'motivo': 'objetivo_ya_alcanzado', 'ajustes': []}

    contribuciones = pd.Series(coef * x_std, index=feature_names)
    orden_categorias = sorted(
        CATEGORIAS_AJUSTABLES,
        key=lambda c: contribuciones.get(f'{c}_lag1', 0.0)
    )  # más negativo (penaliza más el ahorro) primero

    ajustes = []
    restante = brecha
    for cat in orden_categorias:
        if restante <= 0:
            break
        gasto_actual = fila_pronostico[f'{cat}_lag1']
        if pd.isna(gasto_actual) or gasto_actual <= 0:
            continue
        tope = TOPE_REDUCCION[FLEXIBILIDAD_CATEGORIAS[cat]] * gasto_actual
        reduccion = round(min(tope, restante), 2)
        if reduccion <= 0:
            continue
        ajustes.append({
            'categoria': cat,
            'gasto_actual_ultimo_mes': round(gasto_actual, 2),
            'reduccion_sugerida_eur': reduccion,
            'reduccion_sugerida_pct': round(reduccion / gasto_actual * 100, 1),
        })
        restante = round(restante - reduccion, 2)

    ahorro_estimado_tras_ajuste = round(ahorro_predicho_fila + (brecha - restante), 2)
    tasa_estimada_tras_ajuste = round(
        ahorro_estimado_tras_ajuste / salario_proxy_fila * 100, 2
    ) if salario_proxy_fila else np.nan

    return {
        'requiere_ajuste': True,
        'motivo': f'proyeccion_por_debajo_de_{objetivo_pct:.0f}pct',
        'objetivo_pct': objetivo_pct,
        'brecha_ahorro_eur': brecha,
        'brecha_cubierta_eur': round(brecha - restante, 2),
        'brecha_cubierta_pct': round((brecha - restante) / brecha * 100, 1) if brecha else 0.0,
        'ahorro_estimado_tras_ajuste': ahorro_estimado_tras_ajuste,
        'tasa_ahorro_estimada_tras_ajuste': tasa_estimada_tras_ajuste,
        'ajustes': ajustes,
    }
