"""Excepciones del dominio."""


class UsuarioNoEncontrado(Exception):
    """El usuario no existe en la fuente de datos."""


class DatosInsuficientes(Exception):
    """El usuario no tiene histórico suficiente para proyectar (el
    Modelo 1-bis necesita al menos 3 meses reales)."""


class ErrorLLM(Exception):
    """Fallo al llamar al modelo de lenguaje o respuesta no válida."""
