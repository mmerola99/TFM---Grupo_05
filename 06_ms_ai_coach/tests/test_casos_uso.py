"""Tests del caso de uso del Asesor IA con el LLM simulado."""
import pytest

from app.application.hechos import construir_hechos
from app.application.plantillas import narrativa_plantilla
from app.application.prompts import ESTRATEGIAS, prompt_few_shot
from app.application.use_cases import ServicioCoach
from app.domain.entities import AjusteGasto
from app.domain.guardrails import verificar_narrativa
from app.domain.health_score import calcular_health_score
from app.domain.senales import detectar_senales
from app.infrastructure.llm_mock import MockLLMClient

from conftest import MotorFalso, RepoFalso, diagnostico_ejemplo


def servicio(modo='fiel', registro=None, motor=None):
    llm = None if modo is None else MockLLMClient(modo)
    return ServicioCoach(RepoFalso(), motor or MotorFalso(), llm, registro)


@pytest.mark.parametrize('estrategia', ESTRATEGIAS)
def test_llm_fiel_supera_controles(estrategia, registro):
    a = servicio('fiel', registro).asesoramiento(7, estrategia=estrategia)
    assert a.origen_texto == 'llm' and a.incidencias_control == []
    assert a.estrategia_prompt == estrategia
    assert all(o.title and o.description for o in a.oportunidades)
    assert all(s.message for s in a.senales)
    llamadas = [e for e in registro.eventos if e['evento'] == 'llamada_llm']
    assert len(llamadas) == (2 if estrategia == 'encadenado' else 1)
    assert all('prompt_usuario' in e for e in llamadas)


def test_llm_infiel_se_sustituye_por_plantilla():
    a = servicio('infiel').asesoramiento(7)
    assert a.origen_texto == 'plantilla' and a.motivo_plantilla == 'controles_no_superados'
    assert any('producto_inversion' in i for i in a.incidencias_control)
    assert any('cifra no presente' in i for i in a.incidencias_control)
    assert 'invertir' not in a.resumen


def test_error_llm_usa_plantilla():
    a = servicio('error').asesoramiento(7)
    assert a.origen_texto == 'plantilla' and a.motivo_plantilla.startswith('error_llm')


def test_sin_llm_usa_plantilla():
    a = servicio(None).asesoramiento(7)
    assert a.origen_texto == 'plantilla' and a.motivo_plantilla == 'sin_llm'


def test_oportunidades_priorizadas_y_sin_residuos():
    ajustes = [AjusteGasto('otros', 150.0, 0.35, 0.2), AjusteGasto('transporte', 200.0, 20.0, 10.0),
               AjusteGasto('alimentacion', 500.0, 50.0, 10.0), AjusteGasto('ocio', 100.0, 20.0, 20.0)]
    motor = MotorFalso({7: diagnostico_ejemplo(7, ajustes=ajustes)})
    a = servicio('fiel', motor=motor).asesoramiento(7)
    assert [o.category for o in a.oportunidades][0] == 'alimentacion'
    assert len(a.oportunidades) == 3 and 'otros' not in [o.category for o in a.oportunidades]


def test_estado_vacio():
    a = servicio('fiel').asesoramiento(8)
    assert a.estado_vacio and a.oportunidades == [] and a.senales == []
    assert '¡Sigue así!' in a.resumen


def test_cache_por_usuario_y_estrategia():
    s = servicio('fiel')
    assert s.asesoramiento(7) is s.asesoramiento(7)
    assert s.asesoramiento(7, 'zero_shot') is not s.asesoramiento(7, 'few_shot')


@pytest.mark.parametrize('ahorro,tasa,buffer', [(174.04, 6.41, 0.51), (-321.9, -11.86, 0.2),
                                                 (480.0, 17.68, 7.5), (1234.56, 12.0, 0.3)])
def test_plantillas_superan_siempre_los_controles(ahorro, tasa, buffer):
    d = diagnostico_ejemplo(ahorro=ahorro, tasa=tasa, buffer=buffer, requiere_ajuste=tasa < 10.52)
    hs = calcular_health_score(d.user_id, d.indicadores)
    senales = detectar_senales(d)
    ops = ServicioCoach(RepoFalso(), MotorFalso())._oportunidades_base(d)
    hechos = construir_hechos(d, hs, senales, ops)
    n = narrativa_plantilla(hechos)
    assert verificar_narrativa(n, hechos, [o.category for o in ops], [s.tipo for s in senales]) == []


def test_hechos_minimizan_datos_personales():
    d = diagnostico_ejemplo()
    hechos = construir_hechos(d, calcular_health_score(7, d.indicadores), [], [])
    texto = prompt_few_shot(hechos)
    assert 'edad' not in str(hechos) and 'user_id' not in hechos
    assert '"edad"' not in texto.split('USUARIO ACTUAL')[1]


def test_estrategia_desconocida():
    with pytest.raises(ValueError):
        servicio('fiel').asesoramiento(7, estrategia='otra')
