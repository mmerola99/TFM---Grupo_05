"""
API REST del microservicio (rutas del diseño técnico de aicoach-ms-ai-coach).

Identificación del usuario: en la arquitectura final el API Gateway valida
el JWT y el servicio toma el usuario del token. En el prototipo, sin
autenticación, el usuario se indica con la cabecera `X-User-Id` o con el
parámetro `user_id` (cómodo para probar desde /docs).
"""
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request

from app.application.plantillas import MENSAJE_ESTADO_VACIO
from app.application.prompts import ESTRATEGIAS
from app.domain import health_score as HS
from app.domain.exceptions import DatosInsuficientes, UsuarioNoEncontrado
from app.interfaces import dto

router = APIRouter(prefix='/api/v1/ai', tags=['AI Coach'])


def _usuario(x_user_id: Optional[int], user_id: Optional[int]) -> int:
    uid = x_user_id if x_user_id is not None else user_id
    if uid is None:
        raise HTTPException(400, 'Indica el usuario con la cabecera X-User-Id o el parámetro user_id.')
    return uid


def _servicio(request: Request):
    return request.app.state.servicio


def _ejecutar(funcion, *args, **kwargs):
    try:
        return funcion(*args, **kwargs)
    except UsuarioNoEncontrado as e:
        raise HTTPException(404, str(e))
    except DatosInsuficientes as e:
        raise HTTPException(422, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _traza(a) -> dto.TrazabilidadDTO:
    return dto.TrazabilidadDTO(origen_texto=a.origen_texto, estrategia_prompt=a.estrategia_prompt,
                               modelo_llm=a.modelo_llm, motivo_plantilla=a.motivo_plantilla,
                               incidencias_control=a.incidencias_control)


UsuarioCabecera = Header(None, alias='X-User-Id')
UsuarioQuery = Query(None, description='Solo prototipo: alternativa a la cabecera X-User-Id')
EstrategiaQuery = Query(None, description=f"Estrategia de prompt: {', '.join(ESTRATEGIAS)}")


@router.get('/health-score', response_model=dto.HealthScoreDTO, summary='Health Score actual y etiqueta')
def health_score(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
                 user_id: Optional[int] = UsuarioQuery):
    hs = _ejecutar(_servicio(request).health_score, _usuario(x_user_id, user_id))
    return dto.HealthScoreDTO(score=hs.score, label=hs.label, calculated_at=hs.calculated_at)


@router.get('/health-score/detail', response_model=dto.HealthScoreDetailDTO,
            summary='Desglose de los 3 factores del Health Score, con explicación y consejos')
def health_score_detail(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
                        user_id: Optional[int] = UsuarioQuery):
    hs = _ejecutar(_servicio(request).health_score, _usuario(x_user_id, user_id))
    return dto.HealthScoreDetailDTO(
        score=hs.score, label=hs.label, calculated_at=hs.calculated_at,
        factores=[dto.ScoreFactorDTO(**asdict(f)) for f in hs.factores],
        como_se_calcula={'Capacidad de ahorro': f"{HS.PESOS['capacidad_ahorro']:.0%}",
                         'Peso de gastos fijos': f"{HS.PESOS['gastos_fijos']:.0%}",
                         'Buffer de liquidez': f"{HS.PESOS['buffer_liquidez']:.0%}"})


@router.get('/signals', response_model=dto.SignalsDTO, summary='Señales de liquidez activas (máx. 2)')
def signals(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
            user_id: Optional[int] = UsuarioQuery, estrategia: Optional[str] = EstrategiaQuery):
    a = _ejecutar(_servicio(request).asesoramiento, _usuario(x_user_id, user_id), estrategia)
    return dto.SignalsDTO(items=[dto.LiquiditySignalDTO(**{k: v for k, v in asdict(s).items() if k != 'user_id'})
                                 for s in a.senales], trazabilidad=_traza(a))


@router.get('/recommendations', response_model=dto.RecommendationsDTO,
            summary='Oportunidades de ahorro (máx. 3, priorizadas por impacto)')
def recommendations(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
                    user_id: Optional[int] = UsuarioQuery, estrategia: Optional[str] = EstrategiaQuery):
    a = _ejecutar(_servicio(request).asesoramiento, _usuario(x_user_id, user_id), estrategia)
    return dto.RecommendationsDTO(
        items=[dto.SavingOpportunityDTO(**{k: v for k, v in asdict(o).items() if k != 'user_id'})
               for o in a.oportunidades],
        estado_vacio=a.estado_vacio, mensaje_estado_vacio=MENSAJE_ESTADO_VACIO if a.estado_vacio else None,
        trazabilidad=_traza(a))


@router.get('/advisor', response_model=dto.AdvisorDTO,
            summary='Pantalla Asesor IA completa: resumen, señales y oportunidades')
def advisor(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
            user_id: Optional[int] = UsuarioQuery, estrategia: Optional[str] = EstrategiaQuery):
    a = _ejecutar(_servicio(request).asesoramiento, _usuario(x_user_id, user_id), estrategia)
    return dto.AdvisorDTO(
        resumen=a.resumen,
        senales=[dto.LiquiditySignalDTO(**{k: v for k, v in asdict(s).items() if k != 'user_id'})
                 for s in a.senales],
        oportunidades=[dto.SavingOpportunityDTO(**{k: v for k, v in asdict(o).items() if k != 'user_id'})
                       for o in a.oportunidades],
        estado_vacio=a.estado_vacio, trazabilidad=_traza(a), created_at=a.created_at)


@router.get('/diagnostico', response_model=dto.DiagnosticoDTO,
            summary='Resultados de los modelos para el usuario (proyección, perfil, segmento, explicación)')
def diagnostico(request: Request, x_user_id: Optional[int] = UsuarioCabecera,
                user_id: Optional[int] = UsuarioQuery):
    d = _ejecutar(_servicio(request).diagnostico, _usuario(x_user_id, user_id))
    return dto.DiagnosticoDTO(**asdict(d))
