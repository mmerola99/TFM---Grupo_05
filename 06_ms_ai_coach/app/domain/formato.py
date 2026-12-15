"""Formato de cifras en español y nombres legibles de las categorías."""

NOMBRE_CATEGORIA = {
    'vivienda': 'vivienda',
    'alimentacion': 'alimentación',
    'transporte': 'transporte',
    'ocio': 'ocio',
    'salud': 'salud',
    'educacion': 'educación',
    'otros': 'otros gastos',
}

MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio',
         'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']


def numero_es(valor: float, decimales: int = 2) -> str:
    """1234.5 -> '1.234,50' (separador de miles '.', decimal ',')."""
    texto = f"{abs(valor):,.{decimales}f}".replace(',', '_').replace('.', ',').replace('_', '.')
    return ('-' if valor < 0 else '') + texto


def eur(valor: float) -> str:
    return f"{numero_es(valor, 2)} €"


def pct(valor: float, decimales: int = 1) -> str:
    """10.52 -> '10,5 %'; 10.0 -> '10 %' (sin decimales si son cero)."""
    texto = numero_es(valor, decimales)
    if ',' in texto and set(texto.split(',')[1]) == {'0'}:
        texto = texto.split(',')[0]
    return f"{texto} %"


def mes_texto(aaaa_mm: str) -> str:
    """'2026-08' -> 'agosto de 2026'."""
    anio, mes = aaaa_mm.split('-')
    return f"{MESES[int(mes) - 1]} de {anio}"


def categoria(clave: str) -> str:
    return NOMBRE_CATEGORIA.get(clave, clave)
