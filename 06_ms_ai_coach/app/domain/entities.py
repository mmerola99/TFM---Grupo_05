"""
Entidades del dominio del AI Coach.

Los nombres de HealthScore, LiquiditySignal y SavingOpportunity, sus campos
principales y los endpoints que las sirven siguen el diseño técnico del
microservicio (aicoach-ms-ai-coach, arquitectura hexagonal). El resto de
entidades recoge los resultados de los modelos del TFM (Modelos 1-bis y 2,
capa prescriptiva y segmentación K-Means).
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


def ahora_utc() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------
# Resultados de los modelos para un usuario
# ------------------------------------------------------------------
@dataclass
class FactorExplicativo:
    """Contribución de una variable a la predicción del Modelo 1-bis
    (coeficiente x valor estandarizado), en euros de ahorro."""
    variable: str
    descripcion: str
    contribucion_eur: float


@dataclass
class AjusteGasto:
    categoria: str
    gasto_ultimo_mes_eur: float
    reduccion_sugerida_eur: float
    reduccion_sugerida_pct: float


@dataclass
class PlanAjuste:
    """Salida de la capa prescriptiva (reglas de afilc_core.prescriptivo)."""
    requiere_ajuste: bool
    objetivo_pct: float
    brecha_ahorro_eur: float = 0.0
    brecha_cubierta_pct: float = 0.0
    tasa_ahorro_tras_ajuste_pct: Optional[float] = None
    ajustes: List[AjusteGasto] = field(default_factory=list)


@dataclass
class Segmento:
    id: int
    etiqueta: str                                  # 'S0' ... 'S6'
    tasa_ahorro_mediana_pct: Optional[float] = None
    n_usuarios: Optional[int] = None


@dataclass
class IndicadoresSalud:
    """Indicadores observados (no predichos) con los que se calcula el
    Health Score. Se calculan sobre los últimos meses reales del usuario."""
    meses_considerados: int
    tasa_ahorro_media_pct: float          # capacidad de ahorro
    pct_ingreso_gasto_fijo: float         # peso de gastos fijos (vivienda, salud, educación)
    ahorro_acumulado_eur: float           # proxy del colchón disponible
    gasto_medio_mensual_eur: float
    buffer_meses: float                   # ahorro acumulado / gasto medio mensual


@dataclass
class DiagnosticoUsuario:
    user_id: int
    ultimo_mes_real: str
    mes_proyectado: str
    meses_observados: int
    salario_ultimo_mes_eur: float
    ahorro_ultimo_mes_eur: float
    gasto_ultimo_mes_eur: Dict[str, float]
    ahorro_proyectado_eur: float
    tasa_ahorro_proyectada_pct: float
    umbral_ahorro_pct: float
    perfil_ahorro_proyectado: str
    prob_ahorro_insuficiente: Optional[float]
    factores_explicativos: List[FactorExplicativo]
    plan_ajuste: PlanAjuste
    segmento: Optional[Segmento]
    indicadores: IndicadoresSalud
    versiones_modelos: Dict[str, str] = field(default_factory=dict)


# ------------------------------------------------------------------
# Entidades del diseño del microservicio
# ------------------------------------------------------------------
@dataclass
class ScoreFactor:
    clave: str             # 'capacidad_ahorro' | 'gastos_fijos' | 'buffer_liquidez'
    nombre: str
    peso: float            # 0.40 / 0.30 / 0.30
    valor: float           # valor observado del indicador
    unidad: str            # '%' | 'meses'
    puntuacion: float      # 0-100
    explicacion: str
    tip: Optional[str] = None


@dataclass
class HealthScore:
    user_id: int
    score: int             # 0-100
    label: str             # 'Crítico' | 'Regular' | 'Saludable'
    factores: List[ScoreFactor]
    calculated_at: str = field(default_factory=ahora_utc)


@dataclass
class LiquiditySignal:
    id: str
    user_id: int
    tipo: str              # 'ahorro_negativo' | 'ahorro_bajo' | 'colchon_bajo'
    severity: str          # 'high' | 'medium' | 'low'
    message: str
    projected_days: int    # horizonte de la proyección (mes siguiente)
    created_at: str = field(default_factory=ahora_utc)


@dataclass
class SavingOpportunity:
    id: str
    user_id: int
    category: str
    title: str
    description: str
    estimated_saving: float
    created_at: str = field(default_factory=ahora_utc)


@dataclass
class Asesoramiento:
    """Respuesta completa del Asesor IA para un usuario: textos de la
    pantalla y trazabilidad de cómo se generaron."""
    user_id: int
    resumen: str
    senales: List[LiquiditySignal]
    oportunidades: List[SavingOpportunity]
    estado_vacio: bool
    origen_texto: str                      # 'llm' | 'plantilla'
    estrategia_prompt: Optional[str]
    modelo_llm: Optional[str]
    motivo_plantilla: Optional[str] = None
    incidencias_control: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=ahora_utc)
