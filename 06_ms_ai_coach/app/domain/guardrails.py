"""
Controles automáticos (guardrails) del texto generado por el LLM.

El LLM solo redacta. Antes de mostrar su texto al usuario se comprueba:

1. Fidelidad numérica: toda cifra del texto debe coincidir con una cifra de
   los HECHOS calculados por los modelos y las reglas, o ser un redondeo
   correcto de ella a la precisión con que está escrita (formato español
   1.234,56). Se excluye la escala de la puntuación («30 sobre 100»).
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
    # [v2-evolucion] Regla refinada tras el análisis de errores del experimento A:
    # «invertir» se usa coloquialmente como «gastar» («el mes pasado invertiste
    # 514 € en alimentación»), lo que producía falsos positivos. Ahora solo se
    # marca «invertir/inversión» si va seguido, a pocas palabras, de un término
    # financiero o del ahorro/dinero del usuario.
    'producto_inversion': r'\b(invert|inviert|inversion)\w*\b(\W+\w+){0,4}?\W+(bolsa|fondos?|acciones|cripto\w*|'
                          r'bitcoin|etfs?|mercados?|rentabilidad|productos? financieros?|depositos?|ahorros?|dinero|'
                          r'el resto|lo que sobre)\b|\bacciones (de|en) \w+|\bcomprar acciones\b|'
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


def interpretaciones_con_decimales(cadena: str) -> List[tuple]:
    """Como `interpretaciones`, pero con el número de decimales con que está
    escrita la cifra en cada lectura: ('16,3' -> [(16.3, 1)])."""
    c = cadena.lstrip('-')
    lecturas = []
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+(?:,\d+)?', c):
        lecturas.append((float(c.replace('.', '').replace(',', '.')), len(c.split(',')[1]) if ',' in c else 0))
    if ',' in c and '.' not in c:
        lecturas.append((float(c.replace(',', '.')), len(c.split(',')[1])))
    if re.fullmatch(r'\d+(?:\.\d+)?', c):
        lecturas.append((float(c), len(c.split('.')[1]) if '.' in c else 0))
    return lecturas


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


def cifra_es_fiel(valor: float, permitidas: Iterable[float], decimales: int = None) -> bool:
    """¿Es `valor` una de las cifras permitidas, o un redondeo correcto de
    alguna de ellas?

    [v2-evolucion] Si se conoce con cuántos decimales está escrita la cifra,
    se acepta cualquier redondeo correcto a esa precisión (|valor - p| <=
    media unidad del último decimal). Así se admiten tanto el redondeo
    «al alza» habitual (8,25 -> 8,3) como el de Python (8,25 -> 8,2), y se
    sigue rechazando un truncamiento (16,38 -> 16,3) o una cifra recalculada.
    """
    valor = abs(valor)
    tolerancia = None if decimales is None else 0.5 * 10 ** (-decimales) + 1e-9
    for p in permitidas:
        if abs(valor - p) <= 0.005:
            return True
        if tolerancia is not None:
            if abs(valor - p) <= tolerancia:
                return True
        else:
            for dec in (0, 1, 2):
                if abs(valor - round(p, dec)) <= 1e-6:
                    return True
    return False


# Cifras que forman parte de una escala y no de los HECHOS («30 sobre 100»).
_ESCALAS = re.compile(r'\bsobre 100\b(?!\s*(€|%|euros))|\b(de|sobre) 100 puntos\b')


def verificar_texto(campo: str, texto: str, permitidas: Set[float]) -> List[str]:
    incidencias = []
    if not texto or not texto.strip():
        return [f"{campo}: texto vacío"]
    maximo = LONGITUD_MAXIMA.get(campo.split('.')[-1].split('[')[0])
    if maximo and len(texto) > maximo:
        incidencias.append(f"{campo}: longitud {len(texto)} > {maximo}")
    for cadena in extraer_cifras(_ESCALAS.sub(' ', texto)):
        if not any(cifra_es_fiel(v, permitidas, d) for v, d in interpretaciones_con_decimales(cadena)):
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
