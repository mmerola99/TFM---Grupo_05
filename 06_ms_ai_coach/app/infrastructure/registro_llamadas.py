"""
Registro de llamadas al LLM en formato JSON Lines (una línea por evento):
modelo, estrategia, tokens, latencia, resultado de los controles y, si
COACH_LOG_CONTENIDO=true, el prompt y la respuesta. Permite auditar y
reproducir los experimentos. La clave de la API nunca se registra.

Los datos del prototipo son sintéticos; con datos reales, el contenido de
los prompts sería información personal y no debería registrarse.
"""
import json
import os
import threading
from datetime import datetime, timezone


class RegistroLlamadasJsonl:
    def __init__(self, directorio: str, nombre: str = 'llm_llamadas.jsonl'):
        os.makedirs(directorio, exist_ok=True)
        self.ruta = os.path.join(directorio, nombre)
        self._lock = threading.Lock()

    def registrar(self, evento):
        linea = {'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'), **evento}
        with self._lock, open(self.ruta, 'a', encoding='utf-8') as f:
            f.write(json.dumps(linea, ensure_ascii=False, default=str) + '\n')
