# ============================================================
# verifica_equivalencia.py
# [v2-evolucion] Evolución del TFM (entrega 4)
# ------------------------------------------------------------
# Comprueba que la evolución del código (funciones trasladadas a
# afilc_core/ y registro de modelos) NO ha cambiado ningún resultado
# de la Asignatura 7, en dos niveles:
#
#  A. Equivalencia del ENTRENAMIENTO: las salidas generadas ahora
#     (métricas, segmentación, proyecciones, recomendaciones) son
#     idénticas a las de la versión de referencia (tag Git
#     v1-asignatura8).
#  B. Equivalencia ENTRENAMIENTO-SERVICIO: cargando los modelos del
#     registro (models/) y calculando las variables con afilc_core,
#     como hará el microservicio ms-ai-coach, se obtienen exactamente
#     las mismas proyecciones, recomendaciones y segmentos.
#
# Uso (después de ejecutar modelos_predictivos.py y
# segmentacion_usuarios.py):
#     python verifica_equivalencia.py
#     python verifica_equivalencia.py --referencia RUTA   (carpeta con
#            las salidas de referencia en lugar del tag de Git)
# ============================================================
import argparse
import io
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, RAIZ)
from afilc_core.features import features_proyeccion  # noqa: E402
from afilc_core.prescriptivo import clasificar_perfil_ahorro, generar_recomendacion  # noqa: E402
from afilc_core.registro import cargar_modelo  # noqa: E402
from afilc_core.segmentacion import construir_perfil_usuario  # noqa: E402

TAG = 'v1-asignatura8'
DATA = os.path.join(RAIZ, 'data', 'clean')
TOL_ABS, TOL_REL = 1e-6, 1e-9

# (archivo generado ahora, archivo de referencia en el tag)
SALIDAS = [
    ('data/clean/metricas_modelos.json', 'data/clean/metricas_modelos.json'),
    ('data/clean/segmentacion_diagnostico.json', 'data/clean/segmentacion_diagnostico.json'),
    ('data/clean/metrics/segmentacion_usuarios.csv', 'data/clean/metrics/segmentacion_usuarios.csv'),
    ('data/clean/kpi_usuarios_proyeccion.csv', 'data/clean/metrics/kpi_usuarios_proyeccion.csv'),
    ('data/clean/recomendaciones_prescriptivas.csv', 'data/clean/metrics/recomendaciones_prescriptivas.csv'),
]
resultados = []


def ok(nombre, correcto, detalle=''):
    resultados.append(correcto)
    print(f"  [{'OK' if correcto else 'DIFERENTE'}] {nombre}" + (f" — {detalle}" if detalle else ''))


def leer_referencia(ruta_ref, carpeta_ref):
    if carpeta_ref:
        p = os.path.join(carpeta_ref, ruta_ref)
        return open(p, 'rb').read() if os.path.exists(p) else None
    r = subprocess.run(['git', 'show', f'{TAG}:{ruta_ref}'], cwd=RAIZ, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def iguales(a, b, ruta='', difs=None):
    """Comparación profunda con tolerancia numérica. Devuelve lista de diferencias."""
    difs = [] if difs is None else difs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                difs.append(f"{ruta}/{k}: clave solo en {'actual' if k in a else 'referencia'}")
            else:
                iguales(a[k], b[k], f"{ruta}/{k}", difs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            difs.append(f"{ruta}: longitud {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            iguales(x, y, f"{ruta}[{i}]", difs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (math.isclose(a, b, rel_tol=TOL_REL, abs_tol=TOL_ABS)
                or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
            difs.append(f"{ruta}: {b} -> {a}")
    elif a != b:
        difs.append(f"{ruta}: {b!r} -> {a!r}")
    return difs


def comparar_csv(actual, ref):
    a = pd.read_csv(actual)
    b = pd.read_csv(io.BytesIO(ref))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return [f"estructura distinta: {a.shape} vs {b.shape}"]
    difs = []
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            d = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
            d = d[~(np.isnan(a[c].to_numpy(float)) & np.isnan(b[c].to_numpy(float)))]
            if np.nanmax(d, initial=0) > TOL_ABS:
                difs.append(f"columna {c}: diferencia máxima {np.nanmax(d):.6g}")
        elif not a[c].astype(str).equals(b[c].astype(str)):
            difs.append(f"columna {c}: {int((a[c].astype(str) != b[c].astype(str)).sum())} filas distintas")
    return difs


def parte_a(carpeta_ref):
    print("\nA. EQUIVALENCIA DEL ENTRENAMIENTO (resultados actuales vs. "
          f"{'carpeta ' + carpeta_ref if carpeta_ref else 'tag ' + TAG})")
    for ruta_act, ruta_ref in SALIDAS:
        p_act = os.path.join(RAIZ, ruta_act)
        if not os.path.exists(p_act):
            ok(ruta_act, False, 'no existe: ejecuta antes los scripts de modelado')
            continue
        ref = leer_referencia(ruta_ref, carpeta_ref)
        if ref is None:
            print(f"  [--] {ruta_act} — sin referencia disponible, se omite")
            continue
        if ruta_act.endswith('.json'):
            difs = iguales(json.load(open(p_act, encoding='utf-8')), json.loads(ref.decode('utf-8')))
        else:
            difs = comparar_csv(p_act, ref)
        ok(ruta_act, not difs, '' if not difs else f"{len(difs)} diferencias, p. ej.: " + '; '.join(difs[:3]))


def parte_b():
    print("\nB. EQUIVALENCIA ENTRENAMIENTO-SERVICIO (modelos del registro + afilc_core)")
    df = pd.read_csv(os.path.join(DATA, 'dataset_final_usuarios_tink.csv'))

    # B1. Proyección individual (Modelo 1-bis) y perfil predicho
    art, _ = cargar_modelo('modelo1_ahorro')
    pron, cols = features_proyeccion(df, art['variables_log'])
    assert cols == art['feature_cols'], 'orden de variables distinto al del entrenamiento'
    xs = art['scaler'].transform(pron[cols])
    ahorro = art['modelo'].predict(xs)
    tasa = pd.Series(ahorro / pron['salario_lag1'].replace(0, np.nan).to_numpy() * 100).round(2)
    perfil = tasa.apply(lambda t: clasificar_perfil_ahorro(t, art['umbral_mediana_pct']))
    kpi = pd.read_csv(os.path.join(DATA, 'kpi_usuarios_proyeccion.csv'))
    m = pd.DataFrame({'user_id': pron['user_id'].astype(int), 'serv': np.round(ahorro, 2),
                      'perfil_serv': perfil}).merge(kpi, on='user_id', how='outer', indicator=True)
    d = (m['serv'] - m['ahorro_predicho_mes_proyectado']).abs().max()
    ok('Modelo 1-bis: ahorro proyectado por usuario',
       (m['_merge'] == 'both').all() and d <= 0.01,
       f"{len(m):,} usuarios, diferencia máxima {d:.4f} EUR")
    ok('Perfil de ahorro predicho', (m['perfil_serv'].astype(str) == m['perfil_ahorro_predicho'].astype(str)).all())

    # B2. Capa prescriptiva
    rec = pd.read_csv(os.path.join(DATA, 'recomendaciones_prescriptivas.csv')).set_index('user_id')
    n_dif = 0
    for i in range(len(pron)):
        r = generar_recomendacion(pron.iloc[i], xs[i], art['modelo'].coef_, art['modelo'].intercept_,
                                  cols, tasa.iloc[i], perfil.iloc[i], art['umbral_mediana_pct'])
        ref = rec.loc[int(pron.iloc[i]['user_id'])]
        top = r['ajustes'][0] if r['ajustes'] else None
        iguales_fila = (bool(r['requiere_ajuste']) == bool(ref['requiere_ajuste'])
                        and abs(r.get('brecha_ahorro_eur', 0.0) - ref['brecha_ahorro_eur']) <= 0.01
                        and str(top['categoria'] if top else np.nan) == str(ref['categoria_principal_sugerida'])
                        and abs((top['reduccion_sugerida_eur'] if top else 0.0) - ref['reduccion_principal_eur']) <= 0.01)
        n_dif += not iguales_fila
    ok('Capa prescriptiva: recomendación por usuario', n_dif == 0,
       f"{len(pron):,} usuarios, {n_dif} distintos")

    # B3. Segmentación
    art_s, _ = cargar_modelo('segmentacion_kmeans')
    p_obs = os.path.join(DATA, '_v1_sin_calibrar', 'dataset_final_usuarios_tink.csv')
    df_obs = (pd.read_csv(p_obs, usecols=['user_id', 'gasto_total', 'vivienda', 'alimentacion',
                                          'transporte', 'ocio', 'otros'])
              if os.path.exists(p_obs) else None)
    perfil_u = construir_perfil_usuario(df, df_obs, limites_winsor=art_s['limites_winsor'])
    etiquetas = art_s['modelo'].predict(art_s['scaler'].transform(perfil_u[art_s['features_clustering']].values))
    seg_serv = pd.Series(etiquetas).map(art_s['mapa_clusters']).to_numpy()
    seg_ref = pd.read_csv(os.path.join(DATA, 'metrics', 'segmentacion_usuarios.csv'))
    m2 = pd.DataFrame({'user_id': perfil_u['user_id'], 'serv': seg_serv}).merge(seg_ref[['user_id', 'cluster']], on='user_id')
    coinc = (m2['serv'] == m2['cluster']).mean() * 100
    ok('Segmentación: segmento por usuario', coinc == 100.0, f"{len(m2):,} usuarios, coincidencia {coinc:.2f} %")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--referencia', help='carpeta raíz con las salidas de referencia (por defecto: tag de Git)')
    args = ap.parse_args()
    print('=' * 60)
    print('VERIFICACIÓN DE EQUIVALENCIA — evolución v2')
    print('=' * 60)
    parte_a(args.referencia)
    parte_b()
    print('\n' + '=' * 60)
    print('RESULTADO: ' + ('EQUIVALENTE' if all(resultados) else
                           f'HAY DIFERENCIAS ({resultados.count(False)} comprobaciones)'))
    print('=' * 60)
    sys.exit(0 if all(resultados) else 1)
