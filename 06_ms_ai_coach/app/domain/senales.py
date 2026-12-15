"""
Señales de liquidez (pantalla Asesor IA, sección «Señales de liquidez»).

Regla del diseño del microservicio: solo se generan si el saldo proyectado
es negativo o inferior al 10 % del ingreso medio. Con datos mensuales, el
«saldo proyectado» se aproxima con el ahorro previsto por el Modelo 1-bis
para el mes siguiente (ingresos menos gastos del mes). Se añade una tercera
regla con el buffer de liquidez del Health Score. Máximo 2 señales.

Este módulo decide QUÉ señales hay y con qué severidad; el texto lo redacta
después el LLM (o la plantilla), a partir de estos mismos datos.
"""
from typing import List

from .entities import DiagnosticoUsuario, LiquiditySignal

UMBRAL_AHORRO_BAJO_PCT = 10.0      # «< 10 % del ingreso medio» (diseño)
UMBRAL_COLCHON_MESES = 1.0
HORIZONTE_DIAS = 30                # la proyección es del mes siguiente
MAX_SENALES = 2


def detectar_senales(d: DiagnosticoUsuario) -> List[LiquiditySignal]:
    senales = []
    if d.ahorro_proyectado_eur < 0:
        senales.append(LiquiditySignal(
            id=f"{d.user_id}-{d.mes_proyectado}-ahorro_negativo", user_id=d.user_id,
            tipo='ahorro_negativo', severity='high', message='', projected_days=HORIZONTE_DIAS))
    elif d.tasa_ahorro_proyectada_pct < UMBRAL_AHORRO_BAJO_PCT:
        senales.append(LiquiditySignal(
            id=f"{d.user_id}-{d.mes_proyectado}-ahorro_bajo", user_id=d.user_id,
            tipo='ahorro_bajo', severity='medium', message='', projected_days=HORIZONTE_DIAS))
    if d.indicadores.buffer_meses < UMBRAL_COLCHON_MESES:
        senales.append(LiquiditySignal(
            id=f"{d.user_id}-{d.mes_proyectado}-colchon_bajo", user_id=d.user_id,
            tipo='colchon_bajo', severity='medium', message='', projected_days=HORIZONTE_DIAS))
    return senales[:MAX_SENALES]
