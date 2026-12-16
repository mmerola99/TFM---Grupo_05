"""
Plantillas deterministas: redactan los mismos textos que el LLM a partir de
los HECHOS, sin modelo de lenguaje.

Se usan (1) como alternativa segura cuando el texto del LLM no supera los
controles o la llamada falla, y (2) como línea base en los experimentos
(07_experimentos_ia): el LLM debe aportar algo frente a una plantilla fija.
"""
from typing import Dict

from app.domain.formato import categoria, eur, mes_texto, numero_es, pct

MENSAJE_ESTADO_VACIO = "Tus finanzas están bajo control este mes. ¡Sigue así!"


def texto_resumen(h: Dict) -> str:
    mes = mes_texto(h['mes_proyectado'])
    if h['situacion'] == 'gastos_superan_ingresos':
        texto = (f"Para {mes} prevemos que tus gastos superen a tus ingresos en "
                 f"{eur(abs(h['ahorro_previsto_eur']))}.")
    elif h['situacion'] == 'por_debajo_del_objetivo':
        texto = (f"Para {mes} prevemos que ahorres {eur(h['ahorro_previsto_eur'])}, el "
                 f"{pct(h['tasa_ahorro_prevista_pct'])} de tus ingresos, por debajo del objetivo del "
                 f"{pct(h['objetivo_ahorro_pct'])}.")
    else:
        texto = (f"Para {mes} prevemos que ahorres {eur(h['ahorro_previsto_eur'])}, el "
                 f"{pct(h['tasa_ahorro_prevista_pct'])} de tus ingresos: alcanzas el objetivo del "
                 f"{pct(h['objetivo_ahorro_pct'])}.")
    if h['oportunidades'] and h.get('tasa_ahorro_tras_ajustes_pct') is not None:
        texto += (f" Con los ajustes sugeridos tu tasa de ahorro podría llegar al "
                  f"{pct(h['tasa_ahorro_tras_ajustes_pct'])}.")
    elif not h['oportunidades'] and not h['senales']:
        texto += " " + MENSAJE_ESTADO_VACIO
    return texto


def texto_oportunidad(o: Dict) -> Dict:
    nombre = categoria(o['categoria'])
    return {
        'categoria': o['categoria'],
        'titulo': f"Puedes ahorrar en {nombre}",
        'descripcion': (f"El mes pasado gastaste {eur(o['gasto_ultimo_mes_eur'])} en {nombre}. "
                        f"Si lo reduces un {pct(o['reduccion_pct'])}, podrías ahorrar unos "
                        f"{eur(o['ahorro_estimado_eur'])}."),
    }


def texto_senal(s: Dict) -> Dict:
    if s['tipo'] == 'ahorro_negativo':
        msg = (f"Tus gastos podrían superar a tus ingresos el próximo mes en {eur(s['deficit_previsto_eur'])}. "
               "Considera reducir gastos variables.")
    elif s['tipo'] == 'ahorro_bajo':
        msg = (f"Tu ahorro previsto para el próximo mes es del {pct(s['tasa_ahorro_prevista_pct'])} "
               f"de tus ingresos, por debajo del {pct(s['umbral_pct'])}. Revisa tus gastos variables.")
    elif s['meses_de_gasto_cubiertos'] < 0.1:
        msg = ("Todavía no tienes un ahorro acumulado que cubra tu gasto habitual. Reservar una parte fija "
               "cada mes te ayudará a crear ese colchón.")
    else:
        msg = (f"Tu ahorro acumulado cubriría unos {numero_es(s['meses_de_gasto_cubiertos'], 1)} meses "
               "de gasto habitual. Reservar una parte fija cada mes te ayudará a ampliar ese colchón.")
    return {'tipo': s['tipo'], 'mensaje': msg}


def narrativa_plantilla(h: Dict) -> Dict:
    return {
        'resumen': texto_resumen(h),
        'oportunidades': [texto_oportunidad(o) for o in h['oportunidades']],
        'senales': [texto_senal(s) for s in h['senales']],
    }
