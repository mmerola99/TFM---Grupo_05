"""
Ensamblado de dependencias: crea los adaptadores según la configuración y
los inyecta en el caso de uso. Es el único punto que conoce a la vez los
puertos y sus implementaciones concretas.
"""
from typing import Optional

from app.application.use_cases import ServicioCoach
from app.core.config import Configuracion, cargar_configuracion
from app.infrastructure.datos_csv import CsvHistorialRepository
from app.infrastructure.motor_modelos import MotorModelosAfilc
from app.infrastructure.registro_llamadas import RegistroLlamadasJsonl


def crear_llm(cfg: Configuracion, proveedor: Optional[str] = None):
    proveedor = (proveedor or cfg.proveedor_llm).lower()
    if proveedor in ('ninguno', 'plantilla', 'none'):
        return None
    if proveedor.startswith('mock'):
        from app.infrastructure.llm_mock import MockLLMClient
        modo = proveedor.split(':', 1)[1] if ':' in proveedor else 'fiel'
        return MockLLMClient(modo)
    if proveedor == 'gemini':
        from app.infrastructure.llm_gemini import GeminiLLMClient
        return GeminiLLMClient(api_key=cfg.gemini_api_key, modelo=cfg.gemini_modelo,
                               temperatura=cfg.gemini_temperatura, thinking_level=cfg.gemini_thinking_level,
                               seed=cfg.gemini_seed, timeout_s=cfg.gemini_timeout_s, pausa_s=cfg.gemini_pausa_s)
    raise ValueError(f"COACH_LLM desconocido: {proveedor} (opciones: mock, mock:infiel, gemini, ninguno)")


def crear_servicio(cfg: Optional[Configuracion] = None, proveedor_llm: Optional[str] = None,
                   estrategia: Optional[str] = None) -> ServicioCoach:
    cfg = cfg or cargar_configuracion()
    repositorio = CsvHistorialRepository(cfg.ruta_dataset, cfg.ruta_dataset_observado)
    motor = MotorModelosAfilc(cfg.dir_modelos, cfg.ruta_segmentos)
    return ServicioCoach(repositorio=repositorio, motor=motor, llm=crear_llm(cfg, proveedor_llm),
                         registro=RegistroLlamadasJsonl(cfg.dir_logs),
                         estrategia=estrategia or cfg.estrategia_prompt,
                         registrar_contenido=cfg.log_contenido)
