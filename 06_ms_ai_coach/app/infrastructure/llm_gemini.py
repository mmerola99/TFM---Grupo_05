"""
Adaptador de Gemini (SDK oficial `google-genai`).

Decisiones (ver README):
- Modelo estable fijado por configuración (GEMINI_MODELO), nunca un alias
  «latest», para que los resultados sean reproducibles y trazables.
- Salida estructurada: `response_mime_type='application/json'` con el
  esquema Pydantic de la respuesta; además se valida al recibirla.
- Temperatura: por defecto no se envía (se usa la del modelo), porque
  Google recomienda mantener el valor por defecto en la familia Gemini 3;
  se puede fijar con GEMINI_TEMPERATURA. Se envía una semilla (GEMINI_SEED)
  para mejorar la repetibilidad, que aun así no está garantizada.
- Reintentos automáticos con espera exponencial ante 429 (cuota) y 5xx.
- La clave se lee de la variable de entorno GEMINI_API_KEY; nunca se
  escribe en el código, en los logs ni en el repositorio.

El mismo SDK permite pasar a Vertex AI en producción
(`genai.Client(vertexai=True, project=..., location=...)` con la cuenta de
servicio del microservicio y el rol roles/aiplatform.user), sin cambiar el
resto del servicio.
"""
import json
import time
from typing import Optional

from app.application.ports import RespuestaLLM
from app.domain.exceptions import ErrorLLM


class GeminiLLMClient:
    proveedor = 'gemini'

    def __init__(self, api_key: Optional[str], modelo: str, temperatura: Optional[float] = None,
                 thinking_level: Optional[str] = None, seed: Optional[int] = 42,
                 timeout_s: int = 60, pausa_s: float = 0.0, cliente=None):
        from google import genai
        from google.genai import types
        self._types = types
        self.modelo = modelo
        self.temperatura = temperatura
        self.thinking_level = thinking_level
        self.seed = seed
        self.pausa_s = pausa_s
        self._ultima_llamada = 0.0
        if cliente is not None:              # inyección para tests
            self._cliente = cliente
            return
        if not api_key:
            raise ErrorLLM('Falta la variable de entorno GEMINI_API_KEY (ver .env.example).')
        self._cliente = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_s * 1000,
                retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=60.0,
                                                     http_status_codes=[429, 500, 502, 503, 504])))

    def _config(self, prompt_sistema, esquema):
        t = self._types
        kwargs = dict(system_instruction=prompt_sistema, response_mime_type='application/json',
                      response_schema=esquema)
        if self.temperatura is not None:
            kwargs['temperature'] = self.temperatura
        if self.seed is not None:
            kwargs['seed'] = self.seed
        if self.thinking_level:
            kwargs['thinking_config'] = t.ThinkingConfig(thinking_level=self.thinking_level.upper())
        return t.GenerateContentConfig(**kwargs)

    def _respetar_pausa(self):
        """Pausa mínima entre llamadas (cuota por minuto del nivel gratuito)."""
        if self.pausa_s > 0:
            espera = self.pausa_s - (time.monotonic() - self._ultima_llamada)
            if espera > 0:
                time.sleep(espera)
        self._ultima_llamada = time.monotonic()

    def generar_json(self, prompt_sistema, prompt_usuario, esquema) -> RespuestaLLM:
        self._respetar_pausa()
        t0 = time.perf_counter()
        try:
            resp = self._cliente.models.generate_content(
                model=self.modelo, contents=prompt_usuario, config=self._config(prompt_sistema, esquema))
        except Exception as e:                       # errores de red, cuota, clave...
            codigo = getattr(e, 'code', None)
            raise ErrorLLM(f"llamada a Gemini fallida ({codigo or type(e).__name__}): {str(e)[:200]}") from e
        latencia = round((time.perf_counter() - t0) * 1000, 1)

        texto = getattr(resp, 'text', None) or ''
        try:
            datos = json.loads(texto)
            contenido = esquema.model_validate(datos).model_dump()
        except Exception as e:
            raise ErrorLLM(f"respuesta no conforme al esquema: {str(e)[:200]}") from e

        uso = getattr(resp, 'usage_metadata', None)
        return RespuestaLLM(
            contenido=contenido, texto_bruto=texto,
            modelo=getattr(resp, 'model_version', None) or self.modelo,
            tokens_entrada=getattr(uso, 'prompt_token_count', None),
            tokens_salida=getattr(uso, 'candidates_token_count', None),
            latencia_ms=latencia)
