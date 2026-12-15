"""
Punto de entrada del microservicio.

Arranque (desde la carpeta 06_ms_ai_coach):
    uvicorn app.main:app --reload
Documentación interactiva: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app import __version__


def create_app(servicio=None) -> FastAPI:
    """`servicio` permite inyectar un ServicioCoach ya construido (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, 'servicio', None) is None:
            from app.core.contenedor import crear_servicio
            app.state.servicio = crear_servicio()
        yield

    app = FastAPI(title='AFILC — ms-ai-coach', version=__version__, lifespan=lifespan,
                  description='Servicio AI Coach: Health Score, señales de liquidez y oportunidades de '
                              'ahorro a partir de los modelos del TFM, con textos redactados por un LLM '
                              'y verificados automáticamente.')
    app.state.servicio = servicio

    from app.interfaces.api import router
    app.include_router(router)

    @app.get('/health', tags=['Sistema'], summary='Estado del servicio')
    def estado(request: Request):
        s = request.app.state.servicio
        return {'status': 'ok', 'version': __version__,
                'usuarios_disponibles': getattr(s.repositorio, 'n_usuarios', None),
                'llm': None if s.llm is None else {'proveedor': s.llm.proveedor, 'modelo': s.llm.modelo},
                'estrategia_prompt': s.estrategia,
                'modelos': getattr(s.motor, 'versiones', {})}

    return app


app = create_app()
