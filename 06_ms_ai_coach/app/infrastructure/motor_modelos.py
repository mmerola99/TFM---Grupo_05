"""
Adaptador analítico: aplica a un usuario los modelos entrenados del
registro `models/` con el mismo código del entrenamiento (`afilc_core`).

- Modelo 1-bis (Ridge): ahorro previsto del mes siguiente y su explicación
  local (contribución de cada variable).
- Modelo 2 (regresión logística): probabilidad de ahorro insuficiente.
- Capa prescriptiva: brecha frente al objetivo y ajustes por categoría.
- Segmentación K-Means: segmento comportamental del usuario.

La equivalencia entre este cálculo por usuario y los resultados del
entrenamiento se comprueba en tests/test_integracion_modelos.py.
"""
import json
import os
from typing import Optional

import numpy as np
import pandas as pd

from afilc_core.features import features_proyeccion
from afilc_core.prescriptivo import clasificar_perfil_ahorro, generar_recomendacion
from afilc_core.registro import cargar_modelo
from afilc_core.segmentacion import construir_perfil_usuario
from afilc_core.xai import explicacion_local

from app.domain.entities import (AjusteGasto, DiagnosticoUsuario, FactorExplicativo, IndicadoresSalud,
                                 PlanAjuste, Segmento)
from app.domain.exceptions import DatosInsuficientes
from app.domain.formato import categoria

MESES_INDICADORES = 3       # ventana de los indicadores del Health Score
CATEGORIAS_FIJAS = ['vivienda', 'salud', 'educacion']

_DESCRIPCION_VARIABLE = {
    'edad': 'edad', 'perfil_medio': 'perfil laboral', 'perfil_senior': 'perfil laboral',
    'perfil_freelance': 'perfil laboral', 'ipc_lag1': 'inflación (IPC) del mes anterior',
    'ahorro_lag1': 'ahorro del mes anterior', 'ahorro_lag2': 'ahorro de hace dos meses',
    'ahorro_lag3': 'ahorro de hace tres meses', 'ahorro_roll3': 'ahorro medio de los 3 meses anteriores',
    'salario_lag1': 'ingresos del mes anterior', 'salario_roll3': 'ingresos medios de los 3 meses anteriores',
    'gasto_total_lag1': 'gasto total del mes anterior',
    'gasto_total_roll3': 'gasto medio de los 3 meses anteriores',
}


def describir_variable(nombre: str) -> str:
    base = nombre[:-4] if nombre.endswith('_log') else nombre
    if base in _DESCRIPCION_VARIABLE:
        return _DESCRIPCION_VARIABLE[base]
    if base.endswith('_lag1'):
        return f"gasto en {categoria(base[:-5])} del mes anterior"
    return base


class MotorModelosAfilc:
    def __init__(self, dir_modelos: str, ruta_segmentos: Optional[str] = None):
        self.m1, ficha1 = cargar_modelo('modelo1_ahorro', dir_modelos)
        self.m2, ficha2 = cargar_modelo('modelo2_perfil_ahorro', dir_modelos)
        self.seg, ficha_s = cargar_modelo('segmentacion_kmeans', dir_modelos)
        self.versiones = {n: f.get('fecha_entrenamiento', '?')
                          for n, f in [('modelo1_ahorro', ficha1), ('modelo2_perfil_ahorro', ficha2),
                                       ('segmentacion_kmeans', ficha_s)]}
        self.fichas = {'modelo1_ahorro': ficha1, 'modelo2_perfil_ahorro': ficha2,
                       'segmentacion_kmeans': ficha_s}
        self._resumen_segmentos = self._cargar_segmentos(ruta_segmentos)

    @staticmethod
    def _cargar_segmentos(ruta):
        """Tabla descriptiva de los segmentos (salida de
        segmentacion_usuarios.py): mediana de la tasa de ahorro y número de
        usuarios de cada segmento."""
        if not ruta or not os.path.exists(ruta):
            return {}
        with open(ruta, encoding='utf-8') as f:
            diag = json.load(f)
        info = {int(r['cluster']): {'n_usuarios': int(r['n_usuarios'])}
                for r in diag.get('resumen_por_cluster', [])}
        for r in diag.get('recomendaciones_por_segmento', []):
            info.setdefault(int(r['cluster']), {})['mediana'] = r.get('objetivo_personalizado_pct')
        return info

    # ------------------------------------------------------------------
    def diagnosticar(self, user_id: int, historial: pd.DataFrame,
                     historial_observado: Optional[pd.DataFrame] = None) -> DiagnosticoUsuario:
        m1 = self.m1
        pron, cols = features_proyeccion(historial, m1['variables_log'])
        if pron.empty:
            raise DatosInsuficientes(
                f"El usuario {user_id} no tiene al menos 3 meses de histórico: no se puede proyectar.")
        if cols != m1['feature_cols']:
            raise RuntimeError('Las variables no coinciden con las del entrenamiento del Modelo 1')
        fila = pron.iloc[0]

        # Modelo 1-bis: proyección y explicación local
        xs = m1['scaler'].transform(pron[cols])[0]
        ahorro = float(m1['modelo'].predict(xs.reshape(1, -1))[0])
        salario = float(fila['salario_lag1'])
        # Mismo redondeo (numpy) que la tabla kpi_usuarios_proyeccion del entrenamiento
        tasa = float(np.round(ahorro / salario * 100, 2)) if salario else float('nan')
        umbral = float(m1['umbral_mediana_pct'])
        perfil = clasificar_perfil_ahorro(tasa, umbral)
        coef, intercept = m1['modelo'].coef_, m1['modelo'].intercept_
        detalle, _ = explicacion_local(coef, intercept, xs, cols, top_n=6)
        factores = [FactorExplicativo(variable=r.variable, descripcion=describir_variable(r.variable),
                                      contribucion_eur=round(float(r.contribucion), 2))
                    for r in detalle.itertuples()]

        # Modelo 2: probabilidad de ahorro insuficiente el mes siguiente
        m2 = self.m2
        x2 = m2['scaler'].transform(pron[m2['feature_cols']])
        clases = list(m2['modelo'].classes_)
        prob = (float(m2['modelo'].predict_proba(x2)[0][clases.index('ahorro_insuficiente')])
                if 'ahorro_insuficiente' in clases else None)

        # Capa prescriptiva
        rec = generar_recomendacion(fila, xs, coef, intercept, cols, tasa, perfil, umbral)
        plan = PlanAjuste(
            requiere_ajuste=bool(rec['requiere_ajuste']), objetivo_pct=umbral,
            brecha_ahorro_eur=float(rec.get('brecha_ahorro_eur', 0.0)),
            brecha_cubierta_pct=float(rec.get('brecha_cubierta_pct', 0.0)),
            tasa_ahorro_tras_ajuste_pct=rec.get('tasa_ahorro_estimada_tras_ajuste'),
            ajustes=[AjusteGasto(categoria=a['categoria'], gasto_ultimo_mes_eur=float(a['gasto_actual_ultimo_mes']),
                                 reduccion_sugerida_eur=float(a['reduccion_sugerida_eur']),
                                 reduccion_sugerida_pct=float(a['reduccion_sugerida_pct']))
                     for a in rec['ajustes']])

        # Segmentación
        segmento = self._segmento(historial, historial_observado)

        # Indicadores observados para el Health Score
        h = historial.sort_values('fecha')
        ult = h.tail(MESES_INDICADORES)
        ingresos = float(ult['salario'].sum())
        gasto_medio = float(ult['gasto_total'].mean())
        acumulado = float(h['ahorro'].sum())
        ind = IndicadoresSalud(
            meses_considerados=len(ult),
            tasa_ahorro_media_pct=round(float(ult['tasa_ahorro_pct'].mean()), 2),
            pct_ingreso_gasto_fijo=round(float(ult[CATEGORIAS_FIJAS].sum().sum()) / ingresos * 100, 2)
            if ingresos else 0.0,
            ahorro_acumulado_eur=round(acumulado, 2),
            gasto_medio_mensual_eur=round(gasto_medio, 2),
            buffer_meses=round(max(acumulado, 0.0) / gasto_medio, 2) if gasto_medio > 0 else 0.0)

        ultima = h.iloc[-1]
        return DiagnosticoUsuario(
            user_id=user_id, ultimo_mes_real=str(ultima['fecha']), mes_proyectado=str(fila['fecha']),
            meses_observados=len(h), salario_ultimo_mes_eur=round(salario, 2),
            ahorro_ultimo_mes_eur=round(float(ultima['ahorro']), 2),
            gasto_ultimo_mes_eur={c: round(float(ultima[c]), 2)
                                  for c in ['vivienda', 'alimentacion', 'transporte', 'ocio', 'salud',
                                            'educacion', 'otros']},
            ahorro_proyectado_eur=float(np.round(ahorro, 2)), tasa_ahorro_proyectada_pct=tasa,
            umbral_ahorro_pct=umbral, perfil_ahorro_proyectado=str(perfil),
            prob_ahorro_insuficiente=None if prob is None else round(prob, 4),
            factores_explicativos=factores, plan_ajuste=plan, segmento=segmento, indicadores=ind,
            versiones_modelos=self.versiones)

    def _segmento(self, historial, historial_observado) -> Optional[Segmento]:
        seg = self.seg
        perfil = construir_perfil_usuario(historial, historial_observado, limites_winsor=seg['limites_winsor'])
        x = seg['scaler'].transform(perfil[seg['features_clustering']].values)
        etiqueta = int(seg['modelo'].predict(x)[0])
        cluster = int(seg['mapa_clusters'][etiqueta])
        info = self._resumen_segmentos.get(cluster, {})
        mediana = info.get('mediana')
        return Segmento(id=cluster, etiqueta=f"S{cluster}",
                        tasa_ahorro_mediana_pct=None if mediana is None or np.isnan(mediana) else float(mediana),
                        n_usuarios=info.get('n_usuarios'))
