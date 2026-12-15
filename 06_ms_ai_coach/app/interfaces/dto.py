"""DTOs de la API (esquemas de respuesta documentados en /docs)."""
from typing import Dict, List, Optional

from pydantic import BaseModel


class HealthScoreDTO(BaseModel):
    score: int
    label: str
    calculated_at: str


class ScoreFactorDTO(BaseModel):
    clave: str
    nombre: str
    peso: float
    valor: float
    unidad: str
    puntuacion: float
    explicacion: str
    tip: Optional[str] = None


class HealthScoreDetailDTO(HealthScoreDTO):
    factores: List[ScoreFactorDTO]
    como_se_calcula: Dict[str, str]


class LiquiditySignalDTO(BaseModel):
    id: str
    tipo: str
    severity: str
    message: str
    projected_days: int
    created_at: str


class SavingOpportunityDTO(BaseModel):
    id: str
    category: str
    title: str
    description: str
    estimated_saving: float
    created_at: str


class TrazabilidadDTO(BaseModel):
    origen_texto: str
    estrategia_prompt: Optional[str] = None
    modelo_llm: Optional[str] = None
    motivo_plantilla: Optional[str] = None
    incidencias_control: List[str] = []


class SignalsDTO(BaseModel):
    items: List[LiquiditySignalDTO]
    trazabilidad: TrazabilidadDTO


class RecommendationsDTO(BaseModel):
    items: List[SavingOpportunityDTO]
    estado_vacio: bool
    mensaje_estado_vacio: Optional[str] = None
    trazabilidad: TrazabilidadDTO


class AdvisorDTO(BaseModel):
    resumen: str
    senales: List[LiquiditySignalDTO]
    oportunidades: List[SavingOpportunityDTO]
    estado_vacio: bool
    trazabilidad: TrazabilidadDTO
    created_at: str


class FactorExplicativoDTO(BaseModel):
    variable: str
    descripcion: str
    contribucion_eur: float


class AjusteDTO(BaseModel):
    categoria: str
    gasto_ultimo_mes_eur: float
    reduccion_sugerida_eur: float
    reduccion_sugerida_pct: float


class PlanAjusteDTO(BaseModel):
    requiere_ajuste: bool
    objetivo_pct: float
    brecha_ahorro_eur: float
    brecha_cubierta_pct: float
    tasa_ahorro_tras_ajuste_pct: Optional[float] = None
    ajustes: List[AjusteDTO]


class SegmentoDTO(BaseModel):
    id: int
    etiqueta: str
    tasa_ahorro_mediana_pct: Optional[float] = None
    n_usuarios: Optional[int] = None


class IndicadoresDTO(BaseModel):
    meses_considerados: int
    tasa_ahorro_media_pct: float
    pct_ingreso_gasto_fijo: float
    ahorro_acumulado_eur: float
    gasto_medio_mensual_eur: float
    buffer_meses: float


class DiagnosticoDTO(BaseModel):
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
    prob_ahorro_insuficiente: Optional[float] = None
    factores_explicativos: List[FactorExplicativoDTO]
    plan_ajuste: PlanAjusteDTO
    segmento: Optional[SegmentoDTO] = None
    indicadores: IndicadoresDTO
    versiones_modelos: Dict[str, str]
