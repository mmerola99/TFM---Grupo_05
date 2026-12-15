"""Tests de la API REST con dobles de los puertos."""
import pytest
from fastapi.testclient import TestClient

from app.application.use_cases import ServicioCoach
from app.infrastructure.llm_mock import MockLLMClient
from app.main import create_app

from conftest import MotorFalso, RepoFalso


@pytest.fixture
def api():
    servicio = ServicioCoach(RepoFalso(), MotorFalso(), MockLLMClient('fiel'))
    with TestClient(create_app(servicio)) as c:
        yield c


def test_health(api):
    r = api.get('/health')
    assert r.status_code == 200 and r.json()['llm']['proveedor'] == 'mock'


def test_health_score_por_cabecera_y_query(api):
    r1 = api.get('/api/v1/ai/health-score', headers={'X-User-Id': '7'})
    r2 = api.get('/api/v1/ai/health-score', params={'user_id': 7})
    assert r1.status_code == r2.status_code == 200
    assert r1.json()['score'] == r2.json()['score']
    assert r1.json()['label'] in ('Crítico', 'Regular', 'Saludable')


def test_health_score_detail(api):
    j = api.get('/api/v1/ai/health-score/detail', params={'user_id': 7}).json()
    assert [f['clave'] for f in j['factores']] == ['capacidad_ahorro', 'gastos_fijos', 'buffer_liquidez']
    assert j['como_se_calcula'] == {'Capacidad de ahorro': '40%', 'Peso de gastos fijos': '30%',
                                    'Buffer de liquidez': '30%'}


def test_signals_recommendations_advisor(api):
    s = api.get('/api/v1/ai/signals', params={'user_id': 7}).json()
    assert 1 <= len(s['items']) <= 2 and s['trazabilidad']['origen_texto'] == 'llm'
    r = api.get('/api/v1/ai/recommendations', params={'user_id': 7}).json()
    assert 1 <= len(r['items']) <= 3 and not r['estado_vacio']
    a = api.get('/api/v1/ai/advisor', params={'user_id': 7, 'estrategia': 'encadenado'}).json()
    assert a['resumen'] and a['trazabilidad']['estrategia_prompt'] == 'encadenado'


def test_estado_vacio(api):
    r = api.get('/api/v1/ai/recommendations', params={'user_id': 8}).json()
    assert r['estado_vacio'] and r['mensaje_estado_vacio']


def test_diagnostico(api):
    j = api.get('/api/v1/ai/diagnostico', params={'user_id': 7}).json()
    assert j['ahorro_proyectado_eur'] == 174.04 and j['segmento']['etiqueta'] == 'S4'


def test_errores(api):
    assert api.get('/api/v1/ai/health-score').status_code == 400
    assert api.get('/api/v1/ai/health-score', params={'user_id': 999}).status_code == 404
    assert api.get('/api/v1/ai/health-score', params={'user_id': 9}).status_code == 422
    assert api.get('/api/v1/ai/advisor', params={'user_id': 7, 'estrategia': 'x'}).status_code == 400
