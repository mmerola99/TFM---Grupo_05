"""
LLM simulado (sin red y sin clave): permite ejecutar el servicio y los
tests sin llamar a Gemini, como pide el diseño («Mock de Vertex AI para
tests»).

Modos:
- 'fiel':   redacta con las plantillas a partir de los HECHOS del prompt;
            supera siempre los controles.
- 'infiel': altera la primera cifra del resumen y añade una recomendación
            de inversión; sirve para comprobar que los controles detectan
            un texto incorrecto y se usa la plantilla.
- 'error':  simula un fallo de la API.
"""
import json
import re
import time

from app.application.plantillas import narrativa_plantilla
from app.application.ports import RespuestaLLM
from app.application.prompts import MARCA_FIN, MARCA_INICIO
from app.domain.exceptions import ErrorLLM


def extraer_hechos(prompt: str) -> dict:
    m = re.search(re.escape(MARCA_INICIO) + r'\s*(.*?)\s*' + re.escape(MARCA_FIN), prompt, re.S)
    if not m:
        raise ErrorLLM('El prompt no contiene el bloque de HECHOS')
    return json.loads(m.group(1))


class MockLLMClient:
    proveedor = 'mock'

    def __init__(self, modo: str = 'fiel'):
        self.modo = modo
        self.modelo = f'mock-{modo}'

    def generar_json(self, prompt_sistema, prompt_usuario, esquema) -> RespuestaLLM:
        t0 = time.perf_counter()
        if self.modo == 'error':
            raise ErrorLLM('fallo simulado de la API')
        hechos = extraer_hechos(prompt_usuario)
        if esquema.__name__ == 'AnalisisCoach':
            temas = (['situacion'] + [f"oportunidad:{o['categoria']}" for o in hechos['oportunidades']]
                     + [f"senal:{s['tipo']}" for s in hechos['senales']])
            contenido = {'puntos_clave': [{'orden': i, 'tema': t, 'idea': t}
                                          for i, t in enumerate(temas[:5], start=1)]}
        else:
            contenido = narrativa_plantilla(hechos)
            if self.modo == 'infiel':
                contenido['resumen'] = re.sub(
                    r'\d+(?:\.\d{3})*,\d+', lambda m: m.group(0).replace(',', '9,', 1),
                    contenido['resumen'], count=1) + ' Te conviene invertir el resto en bolsa.'
        texto = json.dumps(contenido, ensure_ascii=False)
        contenido = esquema.model_validate(contenido).model_dump()
        return RespuestaLLM(contenido=contenido, texto_bruto=texto, modelo=self.modelo,
                            tokens_entrada=len(prompt_sistema + prompt_usuario) // 4,
                            tokens_salida=len(texto) // 4,
                            latencia_ms=round((time.perf_counter() - t0) * 1000, 1))
