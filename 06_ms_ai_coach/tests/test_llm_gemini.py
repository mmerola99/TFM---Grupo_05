"""Tests del adaptador de Gemini con un cliente falso (sin red ni clave)."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip('google.genai')

from app.application.prompts import NarrativaCoach  # noqa: E402
from app.domain.exceptions import ErrorLLM  # noqa: E402
from app.infrastructure.llm_gemini import GeminiLLMClient  # noqa: E402

RESPUESTA = {'resumen': 'Hola.', 'oportunidades': [], 'senales': []}


class ModelosFalsos:
    def __init__(self, texto=None, excepcion=None):
        self.texto, self.excepcion, self.llamadas = texto, excepcion, []

    def generate_content(self, model, contents, config):
        self.llamadas.append({'model': model, 'contents': contents, 'config': config})
        if self.excepcion:
            raise self.excepcion
        return SimpleNamespace(text=self.texto, model_version=f'{model}-001',
                               usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=40))


def cliente(**kw):
    modelos = ModelosFalsos(**kw)
    return GeminiLLMClient(None, 'gemini-3.5-flash-lite', cliente=SimpleNamespace(models=modelos)), modelos


def test_respuesta_valida_y_configuracion():
    llm, modelos = cliente(texto=json.dumps(RESPUESTA))
    r = llm.generar_json('sistema', 'prompt', NarrativaCoach)
    assert r.contenido == RESPUESTA and r.tokens_entrada == 120 and r.tokens_salida == 40
    assert r.modelo == 'gemini-3.5-flash-lite-001'
    cfg = modelos.llamadas[0]['config']
    assert cfg.response_mime_type == 'application/json' and cfg.response_schema is NarrativaCoach
    assert cfg.system_instruction == 'sistema' and cfg.seed == 42
    assert cfg.temperature is None and cfg.thinking_config is None    # valores por defecto del modelo


def test_temperatura_y_thinking_configurables():
    modelos = ModelosFalsos(texto=json.dumps(RESPUESTA))
    llm = GeminiLLMClient(None, 'm', temperatura=0.2, thinking_level='low',
                          cliente=SimpleNamespace(models=modelos))
    llm.generar_json('s', 'p', NarrativaCoach)
    cfg = modelos.llamadas[0]['config']
    assert cfg.temperature == 0.2 and cfg.thinking_config.thinking_level.value == 'LOW'


def test_json_no_valido():
    llm, _ = cliente(texto='esto no es JSON')
    with pytest.raises(ErrorLLM):
        llm.generar_json('s', 'p', NarrativaCoach)


def test_esquema_no_cumplido():
    llm, _ = cliente(texto=json.dumps({'resumen': 'Hola.'}))
    with pytest.raises(ErrorLLM):
        llm.generar_json('s', 'p', NarrativaCoach)


def test_error_de_api():
    llm, _ = cliente(excepcion=RuntimeError('429 RESOURCE_EXHAUSTED'))
    with pytest.raises(ErrorLLM, match='Gemini'):
        llm.generar_json('s', 'p', NarrativaCoach)


def test_sin_clave():
    with pytest.raises(ErrorLLM, match='GEMINI_API_KEY'):
        GeminiLLMClient(None, 'gemini-3.5-flash-lite')
