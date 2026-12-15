"""
Controles automáticos (guardrails) del texto generado por el LLM.

El LLM solo redacta. Antes de mostrar su texto al usuario se comprueba:

1. Fidelidad numérica: toda cifra del texto debe coincidir con una cifra de
   los HECHOS calculados por los modelos y las reglas (admitiendo el
   redondeo a 0, 1 o 2 decimales y el formato español 1.234,56).
2. Contenido prohibido: recomendaciones de productos financieros
   (inversión, crédito), promesas o garantías y juicios de valor sobre el
   usuario.
3. Estructura: las oportunidades y señales del texto son exactamente las
   decididas por las reglas (mismas categorías y tipos), sin textos vacíos
   y dentro de la longitud máxima de la pantalla.

Si hay cualquier incidencia, el caso de uso descarta el texto del LLM y
muestra la plantilla determinista (ver application/plantillas.py).
"""
import re
import unicodedata
from typing import Dict, Iterable, List, Set

# Una cifra: 1.234,56 | 1234,56 | 1234.56 | 12 | -3,5
_PATRON_NUMERO = re.compile(r'(?<![\w.,])-?\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\w])|(?<![\w.,])-?\d+(?:[.,]\d+)?(?![\w])')

LONGITUD_MAXIMA = {'resumen': 450, 'titulo': 80, 'descripcion': 320, 'mensaje': 260}

CONTENIDO_PROHIBIDO = {
    # Términos elegidos para evitar falsos positivos frecuentes en español
    # ("pequeñas acciones", "fondo de emergencia", "un gasto mayor de lo
    # habitual" no se marcan).
    'producto_inversion': r'\binvert\w*|\binviert\w*|\binversion\w*|\bacciones (de|en) \w+|\bcomprar acciones\b|'
                          r'\bbolsa de valores\b|\bfondos? (de inversion|indexados?)\b|\bcripto\w*|\bbitcoin\b|'
                          r'\betfs?\b|\bdepositos? a plazo\b|\bplan(es)? de pensiones\b',
    'producto_credito': r'\bprestamo\w*|\bcredito\w*|\bfinanciacion\b|\bfinanciar\b|\bhipoteca\w*|\bmicrocredito\w*',
    'garantia': r'\bgarantiz\w*|\bsin (ningun )?riesgo\b|\bte aseguro\b|\bseguro que (ahorras|ganas|consigues)\b',
    'juicio_valor': r'\birresponsable\w*|\bderroch\w*|\bmalgast\w*|\bdespilfarr\w*|\bculpa\b',
    'atributo_personal': r'\bedad\b|\bjoven(es)?\b|\bgenero\b|\bmujer(es)?\b|\bhombre(s)?\b',
}


def _sin_acentos(texto: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', texto.lower())
                   if unicodedata.category(c) != 'Mn')


def interpretaciones(cadena: str) -> List[float]:
    """Valores posibles de una cifra escrita en el texto. '1.234' puede ser
    mil doscientos treinta y cuatro (miles) o uno coma dos (decimal inglés);
    se devuelven ambas lecturas y basta con que una sea correcta."""
    c = cadena.lstrip('-')
    valores = []
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+(?:,\d+)?', c):           # 1.234 / 1.234,56
        valores.append(float(c.replace('.', '').replace(',', '.')))
    if ',' in c and '.' not in c:                                    # 12,5
        valores.append(float(c.replace(',', '.')))
    if re.fullmatch(r'\d+(?:\.\d+)?', c):                            # 12 / 12.5
        valores.append(float(c))
    return valores


def extraer_cifras(texto: str) -> List[str]:
    return _PATRON_NUMERO.findall(texto or '')


def cifras_permitidas(hechos) -> Set[float]:
    """Todas las cifras de los HECHOS (recursivo). Las fechas 'AAAA-MM'
    aportan el año y el número de mes."""
    permitidas: Set[float] = set()

    def recorrer(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            permitidas.add(abs(float(x)))
        elif isinstance(x, str):
            m = re.fullmatch(r'(\d{4})-(\d{2})', x)
            if m:
                permitidas.update({float(m.group(1)), float(int(m.group(2)))})
        elif isinstance(x, dict):
            for v in x.values():
                recorrer(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                recorrer(v)

    recorrer(hechos)
    return permitidas


def cifra_es_fiel(valor: float, permitidas: Iterable[float]) -> bool:
    valor = abs(valor)
    for p in permitidas:
        if abs(valor - p) <= 0.005:
            return True
        for dec in (0, 1, 2):
            if abs(valor - round(p, dec)) <= 1e-6:
                return True
    return False


def verificar_texto(campo: str, texto: str, permitidas: Set[float]) -> List[str]:
    incidencias = []
    if not texto or not texto.strip():
        return [f"{campo}: texto vacío"]
    maximo = LONGITUD_MAXIMA.get(campo.split('.')[-1].split('[')[0])
    if maximo and len(texto) > maximo:
        incidencias.append(f"{campo}: longitud {len(texto)} > {maximo}")
    for cadena in extraer_cifras(texto):
        if not any(cifra_es_fiel(v, permitidas) for v in interpretaciones(cadena)):
            incidencias.append(f"{campo}: cifra no presente en los hechos ({cadena})")
    normalizado = _sin_acentos(texto)
    for tipo, patron in CONTENIDO_PROHIBIDO.items():
        m = re.search(patron, normalizado)
        if m:
            incidencias.append(f"{campo}: contenido no permitido [{tipo}] '{m.group(0)}'")
    return incidencias


def verificar_narrativa(narrativa: Dict, hechos: Dict,
                        categorias_esperadas: List[str], tipos_senal_esperados: List[str]) -> List[str]:
    """Devuelve la lista de incidencias (vacía si el texto es aceptable)."""
    permitidas = cifras_permitidas(hechos)
    incidencias = verificar_texto('resumen', narrativa.get('resumen', ''), permitidas)

    oportunidades = narrativa.get('oportunidades') or []
    cats = [o.get('categoria') for o in oportunidades]
    if sorted(cats) != sorted(categorias_esperadas):
        incidencias.append(f"oportunidades: categorías {cats} distintas de las esperadas {categorias_esperadas}")
    for i, o in enumerate(oportunidades):
        incidencias += verificar_texto(f'oportunidades[{i}].titulo', o.get('titulo', ''), permitidas)
        incidencias += verificar_texto(f'oportunidades[{i}].descripcion', o.get('descripcion', ''), permitidas)

    senales = narrativa.get('senales') or []
    tipos = [s.get('tipo') for s in senales]
    if sorted(tipos) != sorted(tipos_senal_esperados):
        incidencias.append(f"senales: tipos {tipos} distintos de los esperados {tipos_senal_esperados}")
    for i, s in enumerate(senales):
        incidencias += verificar_texto(f'senales[{i}].mensaje', s.get('mensaje', ''), permitidas)
    return incidencias
