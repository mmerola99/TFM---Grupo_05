"""
Construcción de los HECHOS: el único contenido numérico que recibe el LLM.

Principios:
- Todas las cifras salen de los modelos (Modelo 1-bis, capa prescriptiva,
  segmentación) o de reglas deterministas (Health Score, señales).
- Minimización de datos: no se envían al LLM la edad, el perfil laboral ni
  el identificador del usuario; solo lo necesario para redactar.
- Cifras redondeadas a 2 decimales, que son las que el control de
  fidelidad numérica acepta en el texto.
- No se envía la explicación local del Modelo 1-bis (contribución de cada
  variable). Con variables colineales (salario_lag1_log y
  salario_roll3_log, r = 0,96; gasto total y gasto por categoría) los
  coeficientes solo son interpretables conjuntamente y la contribución
  individual puede tener un signo contraintuitivo (p. ej., «tus ingresos
  reducen tu ahorro previsto»). Comunicarla al usuario sería engañoso; se
  mantiene en el endpoint técnico /diagnostico.
"""
from typing import Dict, List

from app.domain.entities import DiagnosticoUsuario, HealthScore, LiquiditySignal, SavingOpportunity
from app.domain.formato import categoria
from app.domain.senales import HORIZONTE_DIAS, UMBRAL_AHORRO_BAJO_PCT

def _r(x):
    return None if x is None else round(float(x), 2)


def construir_hechos(d: DiagnosticoUsuario, hs: HealthScore, senales: List[LiquiditySignal],
                     oportunidades: List[SavingOpportunity]) -> Dict:
    ajustes = {a.categoria: a for a in d.plan_ajuste.ajustes}
    hechos = {
        'mes_proyectado': d.mes_proyectado,
        'horizonte_dias': HORIZONTE_DIAS,
        'ahorro_ultimo_mes_eur': _r(d.ahorro_ultimo_mes_eur),
        'ahorro_previsto_eur': _r(d.ahorro_proyectado_eur),
        'tasa_ahorro_prevista_pct': _r(d.tasa_ahorro_proyectada_pct),
        'objetivo_ahorro_pct': _r(d.umbral_ahorro_pct),
        'situacion': ('gastos_superan_ingresos' if d.ahorro_proyectado_eur < 0 else
                      'por_debajo_del_objetivo' if d.plan_ajuste.requiere_ajuste else
                      'objetivo_alcanzado'),
        'oportunidades': [
            {'categoria': o.category,
             'nombre_categoria': categoria(o.category),
             'gasto_ultimo_mes_eur': _r(ajustes[o.category].gasto_ultimo_mes_eur),
             'ahorro_estimado_eur': _r(o.estimated_saving),
             'reduccion_pct': _r(ajustes[o.category].reduccion_sugerida_pct)}
            for o in oportunidades],
        'senales': [],
        'health_score': {'puntuacion': hs.score, 'etiqueta': hs.label},
    }
    if d.plan_ajuste.requiere_ajuste:
        hechos['brecha_ahorro_eur'] = _r(d.plan_ajuste.brecha_ahorro_eur)
        hechos['tasa_ahorro_tras_ajustes_pct'] = _r(d.plan_ajuste.tasa_ahorro_tras_ajuste_pct)
    if d.segmento is not None and d.segmento.tasa_ahorro_mediana_pct is not None:
        hechos['tasa_ahorro_mediana_usuarios_similares_pct'] = _r(d.segmento.tasa_ahorro_mediana_pct)
    for s in senales:
        h = {'tipo': s.tipo, 'severidad': s.severity}
        if s.tipo == 'ahorro_negativo':
            h['deficit_previsto_eur'] = _r(abs(d.ahorro_proyectado_eur))
        elif s.tipo == 'ahorro_bajo':
            h['tasa_ahorro_prevista_pct'] = _r(d.tasa_ahorro_proyectada_pct)
            h['umbral_pct'] = UMBRAL_AHORRO_BAJO_PCT
        elif s.tipo == 'colchon_bajo':
            h['meses_de_gasto_cubiertos'] = _r(d.indicadores.buffer_meses)
        hechos['senales'].append(h)
    return hechos
