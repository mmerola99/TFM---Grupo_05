"""
Puertos (interfaces) del servicio. La aplicación depende solo de estas
interfaces; los adaptadores concretos están en infrastructure/:

    HistorialRepository  -> CsvHistorialRepository (prototipo); en la
                            arquitectura final, lectura de ms-finance o de
                            la base de datos analítica
    MotorAnalitico       -> MotorModelosAfilc (afilc_core + models/)
    LLMClient            -> GeminiLLMClient | MockLLMClient
    RegistroLlamadas     -> RegistroLlamadasJsonl
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Type

from pydantic import BaseModel

from app.domain.entities import DiagnosticoUsuario


class HistorialRepository(Protocol):
    def historial(self, user_id: int) -> Any:
        """Histórico mensual del usuario (DataFrame usuario-mes). Lanza
        UsuarioNoEncontrado si no existe."""

    def historial_observado(self, user_id: int) -> Optional[Any]:
        """Gasto observado antes de la imputación del gasto estructural, si
        está disponible (lo usa la segmentación)."""


class MotorAnalitico(Protocol):
    def diagnosticar(self, user_id: int, historial: Any,
                     historial_observado: Optional[Any] = None) -> DiagnosticoUsuario:
        """Aplica los modelos del registro al histórico del usuario. Lanza
        DatosInsuficientes si no se puede proyectar."""


@dataclass
class RespuestaLLM:
    contenido: Dict[str, Any]          # JSON ya validado con el esquema
    texto_bruto: str
    modelo: str
    tokens_entrada: Optional[int] = None
    tokens_salida: Optional[int] = None
    latencia_ms: Optional[float] = None


class LLMClient(Protocol):
    proveedor: str
    modelo: str

    def generar_json(self, prompt_sistema: str, prompt_usuario: str,
                     esquema: Type[BaseModel]) -> RespuestaLLM:
        """Genera una respuesta JSON conforme a `esquema`. Lanza ErrorLLM si
        la llamada falla o la respuesta no es válida."""


class RegistroLlamadas(Protocol):
    def registrar(self, evento: Dict[str, Any]) -> None:
        ...
