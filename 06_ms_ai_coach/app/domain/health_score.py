"""
Financial Health Score (0-100), determinista y explicable.

Pesos fijos del diseño del microservicio: capacidad de ahorro 40 %, peso de
gastos fijos 30 %, buffer de liquidez 30 %. Rangos de la etiqueta (diseño de
la pantalla Dashboard): 0-39 Crítico, 40-69 Regular, 70-100 Saludable.

[v2-evolucion] PROPUESTA PROVISIONAL, pendiente de validación del grupo:
el diseño fija los pesos, pero no cómo se puntúa cada factor. Aquí cada
factor se convierte en una puntuación 0-100 con una escala lineal entre dos
referencias, todas ellas parámetros de este módulo:

- Capacidad de ahorro: tasa de ahorro media de los últimos meses reales.
  0 % o menos -> 0 puntos; REF_TASA_AHORRO_PCT (20 %) o más -> 100 puntos.
- Peso de gastos fijos: % del ingreso destinado a gasto rígido (vivienda,
  salud y educación, las categorías que la capa prescriptiva no ajusta).
  REF_GASTO_FIJO_OPTIMO_PCT (35 %) o menos -> 100 puntos;
  REF_GASTO_FIJO_MAXIMO_PCT (70 %) o más -> 0 puntos.
- Buffer de liquidez: el dataset no contiene saldos de cuenta, por lo que
  se usa como aproximación el ahorro acumulado en el histórico dividido por
  el gasto medio mensual (meses de gasto cubiertos). 0 meses -> 0 puntos;
  REF_BUFFER_MESES (6) o más -> 100 puntos.
"""
from typing import List

from .entities import HealthScore, IndicadoresSalud, ScoreFactor
from .formato import numero_es, pct

PESOS = {'capacidad_ahorro': 0.40, 'gastos_fijos': 0.30, 'buffer_liquidez': 0.30}

REF_TASA_AHORRO_PCT = 20.0
REF_GASTO_FIJO_OPTIMO_PCT = 35.0
REF_GASTO_FIJO_MAXIMO_PCT = 70.0
REF_BUFFER_MESES = 6.0
UMBRAL_TIP = 50.0          # se muestra un consejo si el factor puntúa menos

RANGOS_ETIQUETA = [(70, 'Saludable'), (40, 'Regular'), (0, 'Crítico')]


def _escala(valor, cero, cien):
    """Escala lineal: `cero` -> 0 puntos, `cien` -> 100 puntos, con tope."""
    p = (valor - cero) / (cien - cero) * 100
    return round(min(max(p, 0.0), 100.0), 1)


def etiqueta(score: float) -> str:
    for minimo, nombre in RANGOS_ETIQUETA:
        if score >= minimo:
            return nombre
    return 'Crítico'


def calcular_health_score(user_id: int, ind: IndicadoresSalud) -> HealthScore:
    factores: List[ScoreFactor] = []

    p = _escala(ind.tasa_ahorro_media_pct, 0.0, REF_TASA_AHORRO_PCT)
    factores.append(ScoreFactor(
        clave='capacidad_ahorro', nombre='Capacidad de ahorro', peso=PESOS['capacidad_ahorro'],
        valor=round(ind.tasa_ahorro_media_pct, 2), unidad='%', puntuacion=p,
        explicacion=(f"En los últimos {ind.meses_considerados} meses ahorraste de media el "
                     f"{pct(ind.tasa_ahorro_media_pct)} de tus ingresos."),
        tip=(None if p >= UMBRAL_TIP else
             "Revisa los gastos flexibles (ocio y otros) del próximo mes para reservar una parte "
             "fija de tus ingresos al inicio del mes.")))

    p = _escala(ind.pct_ingreso_gasto_fijo, REF_GASTO_FIJO_MAXIMO_PCT, REF_GASTO_FIJO_OPTIMO_PCT)
    factores.append(ScoreFactor(
        clave='gastos_fijos', nombre='Peso de gastos fijos', peso=PESOS['gastos_fijos'],
        valor=round(ind.pct_ingreso_gasto_fijo, 2), unidad='%', puntuacion=p,
        explicacion=(f"Vivienda, salud y educación suponen el {pct(ind.pct_ingreso_gasto_fijo)} "
                     "de tus ingresos."),
        tip=(None if p >= UMBRAL_TIP else
             "Tus gastos fijos ocupan una parte alta de tus ingresos: conviene revisarlos cuando "
             "venzan los contratos (alquiler, seguros, suministros).")))

    p = _escala(ind.buffer_meses, 0.0, REF_BUFFER_MESES)
    factores.append(ScoreFactor(
        clave='buffer_liquidez', nombre='Buffer de liquidez', peso=PESOS['buffer_liquidez'],
        valor=round(ind.buffer_meses, 2), unidad='meses', puntuacion=p,
        explicacion=(f"Tu ahorro acumulado cubriría unos {numero_es(ind.buffer_meses, 1)} meses "
                     "de tu gasto habitual."),
        tip=(None if p >= UMBRAL_TIP else
             "Un colchón de varios meses de gasto te protege ante imprevistos: intenta destinar "
             "una parte del ahorro mensual a ese fondo.")))

    score = round(sum(f.peso * f.puntuacion for f in factores))
    return HealthScore(user_id=user_id, score=int(score), label=etiqueta(score), factores=factores)
