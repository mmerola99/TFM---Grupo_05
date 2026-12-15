"""
Configuración del servicio, leída de variables de entorno.

Si existe el archivo `06_ms_ai_coach/.env`, se carga antes (python-dotenv).
Ese archivo está excluido de Git: la clave de Gemini (GEMINI_API_KEY) no
debe escribirse nunca en el código ni subirse al repositorio.
Ver `.env.example` para la lista completa de variables.
"""
import os
from dataclasses import dataclass
from typing import Optional

from app import RAIZ_REPO

DIR_SERVICIO = os.path.join(RAIZ_REPO, '06_ms_ai_coach')

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(DIR_SERVICIO, '.env'))
except ImportError:  # python-dotenv es opcional
    pass


def _env(nombre, defecto=None):
    valor = os.environ.get(nombre)
    return valor if valor not in (None, '') else defecto


def _env_float(nombre, defecto=None) -> Optional[float]:
    valor = _env(nombre)
    return float(valor) if valor is not None else defecto


def _env_int(nombre, defecto=None) -> Optional[int]:
    valor = _env(nombre)
    return int(valor) if valor is not None else defecto


def _env_bool(nombre, defecto=False) -> bool:
    valor = _env(nombre)
    return defecto if valor is None else valor.strip().lower() in ('1', 'true', 'si', 'sí', 'yes')


@dataclass(frozen=True)
class Configuracion:
    # Datos y modelos
    ruta_dataset: str
    ruta_dataset_observado: str
    ruta_segmentos: str
    dir_modelos: str
    # Modelo de lenguaje
    proveedor_llm: str            # 'mock' | 'gemini'
    estrategia_prompt: str        # 'zero_shot' | 'few_shot' | 'encadenado'
    gemini_modelo: str
    gemini_temperatura: Optional[float]
    gemini_thinking_level: Optional[str]
    gemini_seed: Optional[int]
    gemini_timeout_s: int
    gemini_pausa_s: float
    # Registro de llamadas al LLM
    dir_logs: str
    log_contenido: bool

    @property
    def gemini_api_key(self) -> Optional[str]:
        """La clave se lee en el momento de usarla y no se guarda en el
        objeto de configuración (así no aparece al imprimirlo)."""
        return _env('GEMINI_API_KEY')


def cargar_configuracion() -> Configuracion:
    datos = os.path.join(RAIZ_REPO, 'data', 'clean')
    return Configuracion(
        ruta_dataset=_env('AFILC_DATASET', os.path.join(datos, 'dataset_final_usuarios_tink.csv')),
        ruta_dataset_observado=_env('AFILC_DATASET_OBSERVADO',
                                    os.path.join(datos, '_v1_sin_calibrar', 'dataset_final_usuarios_tink.csv')),
        ruta_segmentos=_env('AFILC_SEGMENTOS', os.path.join(datos, 'segmentacion_diagnostico.json')),
        dir_modelos=_env('AFILC_MODELOS', os.path.join(RAIZ_REPO, 'models')),
        proveedor_llm=_env('COACH_LLM', 'mock').lower(),
        estrategia_prompt=_env('COACH_ESTRATEGIA', 'few_shot').lower(),
        # Modelo estable fijado explícitamente (no un alias "latest", que
        # cambia sin aviso y haría irreproducibles los experimentos).
        gemini_modelo=_env('GEMINI_MODELO', 'gemini-3.5-flash-lite'),
        # Sin valor: se usa la temperatura por defecto del modelo, que es lo
        # que Google recomienda para la familia Gemini 3.
        gemini_temperatura=_env_float('GEMINI_TEMPERATURA'),
        gemini_thinking_level=_env('GEMINI_THINKING_LEVEL'),
        gemini_seed=_env_int('GEMINI_SEED', 42),
        gemini_timeout_s=_env_int('GEMINI_TIMEOUT_S', 60),
        gemini_pausa_s=_env_float('GEMINI_PAUSA_S', 0.0),
        dir_logs=_env('COACH_LOGS', os.path.join(DIR_SERVICIO, 'logs')),
        log_contenido=_env_bool('COACH_LOG_CONTENIDO', True),
    )
