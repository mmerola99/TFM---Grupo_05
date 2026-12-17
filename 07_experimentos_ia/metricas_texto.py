"""
Métricas automáticas de un texto del Asesor IA (sin intervención humana).

Todas se calculan sobre el texto producido por el LLM (o la plantilla),
comparándolo con los HECHOS que recibió:

- supera_controles / tipo de incidencia: resultado de los controles del
  servicio (domain/guardrails.py).
- completitud_resumen: proporción de las cifras clave de la situación que
  el resumen menciona (ahorro previsto, tasa prevista y objetivo; o el
  déficit si los gastos superan a los ingresos).
- referencia_temporal: el resumen sitúa la previsión en el mes proyectado
  (nombre del mes o «próximo mes»).
- completitud_oportunidades: proporción de oportunidades cuya descripción
  menciona el ahorro estimado y el porcentaje de reducción.
- formato_correcto: cifras en formato español (sin punto decimal inglés y
  euros con 0 o 2 decimales). Los porcentajes con 2 decimales («16,38 %»)
  no son un error de formato (el prompt permite redondear, no lo exige): se
  miden aparte como «precisión excesiva», un rasgo de estilo.
- longitud y legibilidad (índice de Fernández Huerta, adaptación al español
  de la fórmula de Flesch; sílabas estimadas por grupos vocálicos).
"""
import re
import unicodedata

from app.domain.formato import MESES
from app.domain.guardrails import cifra_es_fiel, extraer_cifras, interpretaciones_con_decimales

RE_DECIMAL_INGLES = re.compile(r'(?<![\d.,])\d+\.\d{1,2}(?![\d])')
RE_EUROS_1_DECIMAL = re.compile(r'(?<![\d.,])\d+(?:\.\d{3})*,\d(?!\d)\s?€')
RE_PCT_2_DECIMALES = re.compile(r'\d+,\d{2}\s?%')
RE_VOCALES = re.compile(r'[aeiouáéíóúü]+')


def _norm(texto):
    return ''.join(c for c in unicodedata.normalize('NFD', (texto or '').lower())
                   if unicodedata.category(c) != 'Mn')


def menciona(texto, valor):
    """¿El texto contiene una cifra que corresponda a `valor` (con redondeo)?"""
    return any(cifra_es_fiel(v, [abs(valor)], d) for c in extraer_cifras(texto)
               for v, d in interpretaciones_con_decimales(c))


def textos(narrativa):
    partes = [narrativa.get('resumen', '')]
    for o in narrativa.get('oportunidades', []):
        partes += [o.get('titulo', ''), o.get('descripcion', '')]
    partes += [s.get('mensaje', '') for s in narrativa.get('senales', [])]
    return [p for p in partes if p]


def fernandez_huerta(texto):
    """206,84 - 0,60·P - 1,02·F; P = sílabas por 100 palabras, F = frases
    por 100 palabras. Valores más altos = texto más fácil."""
    palabras = [p for p in re.findall(r"[a-záéíóúüñ]+", texto.lower())]
    if not palabras:
        return None
    silabas = sum(max(1, len(RE_VOCALES.findall(p))) for p in palabras)
    frases = max(1, len(re.findall(r'[.!?¡¿]+(?:\s|$)', texto)))
    n = len(palabras)
    return round(206.84 - 0.60 * (silabas / n * 100) - 1.02 * (frases / n * 100), 1)


def tipo_incidencia(inc):
    if 'cifra no presente' in inc:
        return 'cifra_no_fiel'
    if 'contenido no permitido' in inc:
        return 'contenido_prohibido'
    if 'longitud' in inc:
        return 'longitud'
    return 'estructura'


def metricas(narrativa, hechos):
    if narrativa is None:
        return {}
    resumen = narrativa.get('resumen', '')
    if hechos['situacion'] == 'gastos_superan_ingresos':
        clave = [hechos['ahorro_previsto_eur']]
    else:
        clave = [hechos['ahorro_previsto_eur'], hechos['tasa_ahorro_prevista_pct'], hechos['objetivo_ahorro_pct']]
    mes = MESES[int(hechos['mes_proyectado'][5:7]) - 1]
    r = _norm(resumen)

    ops = {o['categoria']: o for o in narrativa.get('oportunidades', [])}
    compl_ops = []
    for o in hechos['oportunidades']:
        desc = (ops.get(o['categoria']) or {}).get('descripcion', '')
        compl_ops.append((menciona(desc, o['ahorro_estimado_eur']) + menciona(desc, o['reduccion_pct'])) / 2)

    todo = ' '.join(textos(narrativa))
    return {
        'completitud_resumen': sum(menciona(resumen, v) for v in clave) / len(clave),
        'referencia_temporal': bool(re.search(rf'\b{_norm(mes)}\b|proximo mes|mes que viene|siguiente mes', r)),
        'completitud_oportunidades': (sum(compl_ops) / len(compl_ops)) if compl_ops else None,
        'decimal_ingles': bool(RE_DECIMAL_INGLES.search(todo)),
        'euros_1_decimal': bool(RE_EUROS_1_DECIMAL.search(todo)),
        'pct_2_decimales': bool(RE_PCT_2_DECIMALES.search(todo)),
        'formato_correcto': not (RE_DECIMAL_INGLES.search(todo) or RE_EUROS_1_DECIMAL.search(todo)),
        'caracteres_resumen': len(resumen),
        'palabras_total': len(re.findall(r'\w+', todo)),
        'legibilidad_fh': fernandez_huerta(todo),
    }
