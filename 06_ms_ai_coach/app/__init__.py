"""
ms-ai-coach — servicio AI Coach de AFILC (prototipo funcional).

[v2-evolucion] Nuevo en la fase de evolución. Implementa en Python el
microservicio `aicoach-ms-ai-coach` del diseño técnico de la arquitectura
final (arquitectura hexagonal, FastAPI):

    domain/          reglas de negocio puras (Health Score, señales,
                     controles de la salida del LLM); no conoce ni los
                     modelos ni Gemini
    application/     casos de uso, puertos (interfaces) y prompts
    infrastructure/  adaptadores: datos (CSV), modelos entrenados
                     (afilc_core + models/), LLM (Gemini o simulado)
    interfaces/      API REST (FastAPI)
    core/            configuración y ensamblado de dependencias

Los modelos predictivos y de segmentación no se reentrenan aquí: se cargan
del registro `models/` y se aplican con el mismo código del entrenamiento
(`afilc_core`). El LLM solo redacta: todas las cifras proceden de los
modelos y de las reglas, y un control automático verifica que el texto
generado no las altera.
"""
import os
import sys

# Raíz del repositorio en el path para importar `afilc_core`.
RAIZ_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RAIZ_REPO not in sys.path:
    sys.path.insert(0, RAIZ_REPO)

__version__ = "0.1.0"
