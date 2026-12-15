"""
Test de integración con los datos y modelos reales del repositorio.

Comprueba que el cálculo del servicio, usuario a usuario, coincide con los
resultados del entrenamiento por lotes (kpi_usuarios_proyeccion.csv,
recomendaciones_prescriptivas.csv y metrics/segmentacion_usuarios.csv)
para una muestra de usuarios. Se omite si faltan el dataset, los modelos o
esas salidas (p. ej., en un clon del repositorio sin los datos completos).
"""
import os

import numpy as np
import pandas as pd
import pytest

from app.core.config import cargar_configuracion

CFG = cargar_configuracion()
DATA = os.path.dirname(CFG.ruta_dataset)
RUTAS = {'kpi': os.path.join(DATA, 'kpi_usuarios_proyeccion.csv'),
         'rec': os.path.join(DATA, 'recomendaciones_prescriptivas.csv'),
         'seg': os.path.join(DATA, 'metrics', 'segmentacion_usuarios.csv')}
N_MUESTRA = 300

faltan = [r for r in [CFG.ruta_dataset, os.path.join(CFG.dir_modelos, 'modelo1_ahorro.joblib'), *RUTAS.values()]
          if not os.path.exists(r)]
pytestmark = [pytest.mark.integracion,
              pytest.mark.skipif(bool(faltan), reason=f'faltan datos o modelos: {faltan}')]


@pytest.fixture(scope='module')
def servicio():
    from app.core.contenedor import crear_servicio
    return crear_servicio(cfg=CFG, proveedor_llm='mock')


@pytest.fixture(scope='module')
def muestra():
    kpi = pd.read_csv(RUTAS['kpi'])
    return kpi.sample(min(N_MUESTRA, len(kpi)), random_state=0).set_index('user_id')


def test_proyeccion_y_perfil_igual_que_entrenamiento(servicio, muestra):
    dif_max, perfiles_distintos = 0.0, 0
    for uid, ref in muestra.iterrows():
        d = servicio.diagnostico(int(uid))
        dif_max = max(dif_max, abs(d.ahorro_proyectado_eur - ref['ahorro_predicho_mes_proyectado']))
        perfiles_distintos += d.perfil_ahorro_proyectado != ref['perfil_ahorro_predicho']
        assert d.mes_proyectado == ref['mes_proyectado']
    assert dif_max <= 0.01 and perfiles_distintos == 0


def test_recomendacion_igual_que_entrenamiento(servicio, muestra):
    rec = pd.read_csv(RUTAS['rec']).set_index('user_id')
    distintos = 0
    for uid in muestra.index:
        p = servicio.diagnostico(int(uid)).plan_ajuste
        r = rec.loc[uid]
        top = p.ajustes[0] if p.ajustes else None
        iguales = (p.requiere_ajuste == bool(r['requiere_ajuste'])
                   and abs(p.brecha_ahorro_eur - (0.0 if pd.isna(r['brecha_ahorro_eur']) else r['brecha_ahorro_eur'])) <= 0.01
                   and str(top.categoria if top else np.nan) == str(r['categoria_principal_sugerida']))
        distintos += not iguales
    assert distintos == 0


def test_segmento_igual_que_entrenamiento(servicio, muestra):
    seg = pd.read_csv(RUTAS['seg']).set_index('user_id')['cluster']
    distintos = sum(servicio.diagnostico(int(uid)).segmento.id != int(seg.loc[uid]) for uid in muestra.index)
    assert distintos == 0


def test_textos_de_la_muestra_superan_los_controles(servicio, muestra):
    fallos = [uid for uid in muestra.index
              if servicio.asesoramiento(int(uid), usar_cache=False).origen_texto != 'llm']
    assert fallos == []
