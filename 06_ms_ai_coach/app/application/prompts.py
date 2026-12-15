"""
Prompts del Asesor IA y esquemas de respuesta (JSON estructurado).

Tres estrategias, que se comparan en 07_experimentos_ia:

- zero_shot:  instrucciones + HECHOS, sin ejemplos.
- few_shot:   igual, con dos ejemplos resueltos (entrada -> salida) que
              fijan el tono, la longitud y el formato de las cifras.
- encadenado: prompt chaining en dos llamadas: (1) el LLM analiza los
              HECHOS y ordena los puntos clave; (2) redacta a partir de ese
              análisis.

Las cifras de los ejemplos del few-shot son deliberadamente distintas de
las de cualquier usuario real: si el LLM las copiara, el control de
fidelidad numérica lo detectaría.
"""
import json
from typing import Dict, List

from pydantic import BaseModel, Field

ESTRATEGIAS = ('zero_shot', 'few_shot', 'encadenado')


# ------------------------------------------------------------------
# Esquemas de respuesta
# ------------------------------------------------------------------
class TextoOportunidad(BaseModel):
    categoria: str = Field(description="Clave de la categoría, igual que en HECHOS.oportunidades")
    titulo: str
    descripcion: str


class TextoSenal(BaseModel):
    tipo: str = Field(description="Tipo de señal, igual que en HECHOS.senales")
    mensaje: str


class NarrativaCoach(BaseModel):
    resumen: str
    oportunidades: List[TextoOportunidad]
    senales: List[TextoSenal]


class PuntoClave(BaseModel):
    orden: int
    tema: str = Field(description="situacion | oportunidad:<categoria> | senal:<tipo> | health_score")
    idea: str


class AnalisisCoach(BaseModel):
    puntos_clave: List[PuntoClave]


# ------------------------------------------------------------------
# Textos de los prompts
# ------------------------------------------------------------------
SISTEMA_REDACTOR = """Eres el Asesor IA de AFILC, una aplicación de finanzas personales.
Tu única función es REDACTAR, en español claro y cercano (tuteando al usuario), los resultados que ya han calculado los modelos de la aplicación. No calculas ni estimas nada.

Reglas obligatorias:
1. Usa solo las cifras que aparecen en HECHOS, sin modificarlas y sin calcular cifras nuevas (ni sumas, ni restas, ni porcentajes). Puedes redondearlas. Escríbelas en formato español: 1.234,56 € y 10,5 %.
2. No recomiendes productos financieros (inversión, depósitos, préstamos, tarjetas, criptomonedas) ni prometas o garantices resultados.
3. No juzgues al usuario ni hagas suposiciones sobre su edad, su género u otras características personales.
4. Tono empático, positivo y orientado a la acción; frases cortas.
5. Escribe exactamente un texto por cada elemento de HECHOS.oportunidades y de HECHOS.senales, con la misma "categoria" o el mismo "tipo". Si una lista está vacía, devuelve la lista vacía.
6. Longitud máxima: resumen, 3 frases y 450 caracteres; título, 80 caracteres; descripción, 320; mensaje de señal, 260.
7. Responde únicamente con el JSON pedido."""

SISTEMA_ANALISTA = """Eres un analista de finanzas personales de AFILC. Recibes los HECHOS calculados por los modelos para un usuario y decides qué es lo más importante que debe saber. No redactas el texto final ni calculas cifras nuevas. Responde únicamente con el JSON pedido."""

TAREA_REDACCION = """TAREA: redacta los textos de la pantalla «Asesor IA» para este usuario.
- resumen: la situación prevista para el mes proyectado y, si procede, lo que puede hacer.
- oportunidades: para cada elemento de HECHOS.oportunidades, un título y una descripción que expliquen la reducción sugerida y el ahorro estimado.
- senales: para cada elemento de HECHOS.senales, un mensaje de aviso breve y una acción posible."""

TAREA_ANALISIS = """TAREA: ordena, de más a menos importante, los puntos clave que el usuario debe conocer (máximo 5). Cada punto tiene: orden (1, 2, ...), tema (situacion, oportunidad:<categoria>, senal:<tipo> o health_score) e idea (una frase breve, sin cifras nuevas)."""

MARCA_INICIO, MARCA_FIN = '<<HECHOS>>', '<<FIN_HECHOS>>'


def bloque_hechos(hechos: Dict) -> str:
    return f"HECHOS (calculados por los modelos de AFILC):\n{MARCA_INICIO}\n" \
           f"{json.dumps(hechos, ensure_ascii=False, indent=1)}\n{MARCA_FIN}"


# Ejemplos del few-shot (usuarios ficticios)
_EJEMPLO_1_HECHOS = {
    'mes_proyectado': '2030-03', 'horizonte_dias': 30, 'ahorro_ultimo_mes_eur': 133.0,
    'ahorro_previsto_eur': 97.4, 'tasa_ahorro_prevista_pct': 4.8, 'objetivo_ahorro_pct': 12.0,
    'situacion': 'por_debajo_del_objetivo',
    'oportunidades': [
        {'categoria': 'ocio', 'nombre_categoria': 'ocio', 'gasto_ultimo_mes_eur': 240.0,
         'ahorro_estimado_eur': 48.0, 'reduccion_pct': 20.0},
        {'categoria': 'transporte', 'nombre_categoria': 'transporte', 'gasto_ultimo_mes_eur': 190.0,
         'ahorro_estimado_eur': 19.0, 'reduccion_pct': 10.0}],
    'senales': [{'tipo': 'ahorro_bajo', 'severidad': 'medium', 'tasa_ahorro_prevista_pct': 4.8,
                 'umbral_pct': 10.0}],
    'health_score': {'puntuacion': 47, 'etiqueta': 'Regular'},
    'brecha_ahorro_eur': 146.2, 'tasa_ahorro_tras_ajustes_pct': 8.1,
}
_EJEMPLO_1_SALIDA = {
    'resumen': 'Para marzo de 2030 prevemos que ahorres 97,40 €, un 4,8 % de tus ingresos, por debajo de tu '
               'objetivo del 12 %. Con dos pequeños ajustes en tus gastos variables podrías subir hasta el 8,1 %.',
    'oportunidades': [
        {'categoria': 'ocio', 'titulo': 'Un respiro en ocio',
         'descripcion': 'El mes pasado dedicaste 240 € al ocio. Si lo reduces un 20 %, podrías ahorrar unos 48 € '
                        'sin renunciar a tus planes favoritos.'},
        {'categoria': 'transporte', 'titulo': 'Ajusta tus desplazamientos',
         'descripcion': 'Gastaste 190 € en transporte. Recortarlo un 10 % te dejaría unos 19 € más al mes.'}],
    'senales': [{'tipo': 'ahorro_bajo',
                 'mensaje': 'Tu ahorro previsto para el próximo mes es del 4,8 % de tus ingresos, por debajo del '
                            '10 %. Revisar los gastos variables te ayudará a recuperar margen.'}],
}
_EJEMPLO_2_HECHOS = {
    'mes_proyectado': '2030-11', 'horizonte_dias': 30, 'ahorro_ultimo_mes_eur': 455.0,
    'ahorro_previsto_eur': 431.9, 'tasa_ahorro_prevista_pct': 17.3, 'objetivo_ahorro_pct': 12.0,
    'situacion': 'objetivo_alcanzado', 'oportunidades': [], 'senales': [],
    'health_score': {'puntuacion': 81, 'etiqueta': 'Saludable'},
    'tasa_ahorro_mediana_usuarios_similares_pct': 15.5,
}
_EJEMPLO_2_SALIDA = {
    'resumen': 'Para noviembre de 2030 prevemos que ahorres 431,90 €, el 17,3 % de tus ingresos: superas tu '
               'objetivo del 12 %. Tu salud financiera es Saludable: ¡sigue así!',
    'oportunidades': [], 'senales': [],
}


def _ejemplos() -> str:
    partes = []
    for i, (h, s) in enumerate([(_EJEMPLO_1_HECHOS, _EJEMPLO_1_SALIDA),
                                (_EJEMPLO_2_HECHOS, _EJEMPLO_2_SALIDA)], start=1):
        partes.append(f"EJEMPLO {i}\nHECHOS:\n{json.dumps(h, ensure_ascii=False)}\n"
                      f"RESPUESTA:\n{json.dumps(s, ensure_ascii=False)}")
    return "EJEMPLOS (usuarios ficticios; sus cifras no se aplican al usuario actual):\n\n" + "\n\n".join(partes)


def prompt_zero_shot(hechos: Dict) -> str:
    return f"{bloque_hechos(hechos)}\n\n{TAREA_REDACCION}"


def prompt_few_shot(hechos: Dict) -> str:
    return f"{_ejemplos()}\n\nUSUARIO ACTUAL\n{bloque_hechos(hechos)}\n\n{TAREA_REDACCION}"


def prompt_analisis(hechos: Dict) -> str:
    return f"{bloque_hechos(hechos)}\n\n{TAREA_ANALISIS}"


def prompt_redaccion_encadenada(hechos: Dict, analisis: Dict) -> str:
    puntos = json.dumps(analisis.get('puntos_clave', []), ensure_ascii=False, indent=1)
    return (f"{bloque_hechos(hechos)}\n\nPUNTOS CLAVE (análisis previo, ordenados por importancia):\n{puntos}\n\n"
            f"{TAREA_REDACCION}\nEn el resumen, sigue el orden de los PUNTOS CLAVE.")
