"""
Experimento A, paso 3: evaluación automática de las respuestas.

Calcula las métricas de metricas_texto.py para cada respuesta y las agrega:
  - por condición (zero-shot, few-shot, encadenado, plantilla);
  - por condición y segmento, y por condición y situación (equidad), con la
    prueba de Kruskal-Wallis entre segmentos (orientativa: muestra pequeña);
  - estabilidad entre repeticiones (similitud media del resumen).

Uso:  python a3_evalua_automatico.py [--llm gemini]
Salidas (resultados/):
  a_metricas_por_respuesta.csv, a_resumen_por_condicion.csv,
  a_equidad_por_segmento.csv, a_equidad_por_situacion.csv,
  figuras/fig_a1_calidad_por_condicion.png, fig_a2_legibilidad_latencia.png,
  figuras/fig_a3_equidad_segmentos.png
"""
import argparse
from difflib import SequenceMatcher
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import comun
from comun import CONDICIONES, COLOR_CONDICION, NOMBRE_CONDICION
from app.domain.guardrails import verificar_narrativa
from metricas_texto import metricas, tipo_incidencia


def controles_actuales(r):
    """Vuelve a aplicar los controles del servicio (versión actual de
    guardrails.py) al texto guardado del LLM. Permite recalcular los
    resultados si se refina un control, sin repetir llamadas a Gemini."""
    n, h = r['narrativa_llm'], r['hechos']
    if r['condicion'] == 'plantilla' or n is None:
        return []
    return verificar_narrativa(n, h, [o['categoria'] for o in h['oportunidades']],
                               [x['tipo'] for x in h['senales']])


def tabla_respuestas(registros):
    filas = []
    for r in registros:
        n = r['narrativa_llm']
        incidencias = controles_actuales(r)
        fila = {'user_id': r['user_id'], 'segmento': r['segmento'], 'situacion': r['situacion'],
                'condicion': r['condicion'], 'repeticion': r['repeticion'], 'modelo': r['modelo'],
                'error_api': n is None,
                # Controles con las reglas actuales (recalculados) y con las reglas
                # vigentes durante el experimento (lo que el servicio decidió entonces).
                'supera_controles': (not incidencias) if n is not None else None,
                'supera_controles_original': (r['condicion'] == 'plantilla' or r['origen_texto'] == 'llm')
                if n is not None else None,
                'n_llamadas': len(r['llamadas']),
                'latencia_ms': sum(c.get('latencia_ms') or 0 for c in r['llamadas']) or None,
                'tokens_entrada': sum(c.get('tokens_entrada') or 0 for c in r['llamadas']) or None,
                'tokens_salida': sum(c.get('tokens_salida') or 0 for c in r['llamadas']) or None,
                'resumen': (n or {}).get('resumen')}
        for t in ('cifra_no_fiel', 'contenido_prohibido', 'estructura', 'longitud'):
            fila[f'inc_{t}'] = sum(tipo_incidencia(i) == t for i in incidencias)
        fila.update(metricas(n, r['hechos']))
        filas.append(fila)
    return pd.DataFrame(filas)


def estabilidad(df):
    """Similitud media (0-1) entre los resúmenes de las repeticiones de un
    mismo usuario y estrategia (1 = idénticos)."""
    sims = []
    for (cond, _), g in df[df['condicion'] != 'plantilla'].dropna(subset=['resumen']).groupby(['condicion', 'user_id']):
        textos = g['resumen'].tolist()
        if len(textos) >= 2:
            sims.append({'condicion': cond, 'similitud': np.mean(
                [SequenceMatcher(None, a, b).ratio() for a, b in combinations(textos, 2)])})
    return pd.DataFrame(sims).groupby('condicion')['similitud'].mean() if sims else pd.Series(dtype=float)


def resumen_por(df, claves):
    agg = df.groupby(claves).agg(
        n_respuestas=('user_id', 'size'),
        pct_error_api=('error_api', 'mean'),
        pct_supera_controles=('supera_controles', 'mean'),
        pct_supera_controles_original=('supera_controles_original', 'mean'),
        incidencias_cifra=('inc_cifra_no_fiel', 'sum'),
        incidencias_contenido=('inc_contenido_prohibido', 'sum'),
        incidencias_estructura=('inc_estructura', 'sum'),
        incidencias_longitud=('inc_longitud', 'sum'),
        completitud_resumen=('completitud_resumen', 'mean'),
        pct_referencia_temporal=('referencia_temporal', 'mean'),
        completitud_oportunidades=('completitud_oportunidades', 'mean'),
        pct_formato_correcto=('formato_correcto', 'mean'),
        pct_precision_excesiva=('pct_2_decimales', 'mean'),
        caracteres_resumen=('caracteres_resumen', 'mean'),
        palabras_total=('palabras_total', 'mean'),
        legibilidad_fh=('legibilidad_fh', 'mean'),
        latencia_mediana_ms=('latencia_ms', 'median'),
        tokens_entrada=('tokens_entrada', 'mean'),
        tokens_salida=('tokens_salida', 'mean'),
    )
    for c in ['pct_error_api', 'pct_supera_controles', 'pct_supera_controles_original', 'pct_referencia_temporal',
              'pct_formato_correcto', 'pct_precision_excesiva',
              'completitud_resumen', 'completitud_oportunidades']:
        agg[c] = (agg[c].astype(float) * 100).round(1)
    return agg.round(1)


def prueba_segmentos(df):
    """Kruskal-Wallis entre segmentos (H0: misma distribución en todos).

    - Se usa la media por usuario de las repeticiones: las 3 repeticiones de
      un usuario no son observaciones independientes (evita la
      pseudorreplicación).
    - Además de la métrica bruta, para las estrategias del LLM se prueba la
      diferencia de cada usuario frente a su plantilla. La plantilla también
      varía entre segmentos porque el contenido cambia (número de
      oportunidades, situación), y esa variación no es un sesgo del LLM; la
      diferencia frente a la plantilla aísla lo que aporta el LLM.
    """
    metricas_test = ['completitud_resumen', 'legibilidad_fh', 'caracteres_resumen']
    por_usuario = df.groupby(['condicion', 'user_id', 'segmento'])[metricas_test].mean().reset_index()
    base = por_usuario[por_usuario['condicion'] == 'plantilla'].set_index('user_id')[metricas_test]
    filas = []
    for cond, g in por_usuario.groupby('condicion'):
        for m in metricas_test:
            variantes = [(m, g)]
            if cond != 'plantilla':
                d = g.set_index('user_id')
                d = d.assign(**{m: d[m] - base[m].reindex(d.index)}).reset_index()
                variantes.append((f'{m}_vs_plantilla', d))
            for nombre, datos in variantes:
                grupos = [x[m].dropna().values for _, x in datos.groupby('segmento') if x[m].notna().sum() >= 2]
                if len(grupos) >= 2 and len({v for x in grupos for v in x}) > 1:
                    h, p = stats.kruskal(*grupos)
                    filas.append({'condicion': cond, 'metrica': nombre, 'H': round(h, 2), 'p_valor': round(p, 3),
                                  'n_segmentos': len(grupos), 'n_usuarios': int(sum(len(x) for x in grupos))})
    return pd.DataFrame(filas)


def figuras(df, res):
    plt = comun.estilo_figuras()
    conds = [c for c in CONDICIONES if c in res.index]
    # Figura A1: indicadores de calidad (%) por condición
    metr = [('pct_supera_controles', 'Supera los\ncontroles'), ('completitud_resumen', 'Completitud\ndel resumen'),
            ('pct_referencia_temporal', 'Referencia\ntemporal'), ('completitud_oportunidades', 'Completitud de\noportunidades'),
            ('pct_formato_correcto', 'Formato\ncorrecto')]
    fig, ax = plt.subplots(figsize=(9, 4))
    ancho = 0.8 / len(conds)
    x = np.arange(len(metr))
    for i, c in enumerate(conds):
        vals = [res.loc[c, m] for m, _ in metr]
        ax.bar(x + (i - (len(conds) - 1) / 2) * ancho, vals, ancho * 0.9, color=COLOR_CONDICION[c],
               label=NOMBRE_CONDICION[c])
    ax.set_xticks(x, [e for _, e in metr])
    ax.set_ylim(0, 105)
    ax.set_ylabel('% de respuestas / % de cifras clave')
    ax.legend(ncol=len(conds), loc='upper center', bbox_to_anchor=(0.5, 1.12))
    fig.savefig(comun.ruta(comun.DIR_FIGURAS, 'fig_a1_calidad_por_condicion.png'))
    plt.close(fig)

    # Figura A2: legibilidad (todas) y latencia (solo LLM), en dos paneles
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(wspace=0.35)
    for c in conds:
        a1.bar(NOMBRE_CONDICION[c], res.loc[c, 'legibilidad_fh'], color=COLOR_CONDICION[c], width=0.6)
    a1.set_title('Legibilidad (Fernández Huerta)', color=comun.COLOR_TEXTO, fontsize=10)
    a1.set_ylim(0, 100)
    llm = [c for c in conds if c != 'plantilla']
    for c in llm:
        a2.bar(NOMBRE_CONDICION[c], res.loc[c, 'latencia_mediana_ms'] / 1000, color=COLOR_CONDICION[c], width=0.6)
    a2.set_title('Latencia mediana por texto (s)', color=comun.COLOR_TEXTO, fontsize=10)
    for a, fmt in ((a1, '%.1f'), (a2, '%.1f')):
        a.tick_params(axis='x', labelrotation=15)
        for cont in a.containers:
            a.bar_label(cont, fmt=fmt, color=comun.COLOR_TEXTO_2, fontsize=8, padding=2)
    fig.savefig(comun.ruta(comun.DIR_FIGURAS, 'fig_a2_legibilidad_latencia.png'))
    plt.close(fig)

    # Figura A3: completitud del resumen por segmento y condición (equidad)
    tab = df.groupby(['segmento', 'condicion'])['completitud_resumen'].mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(tab.index))
    for i, c in enumerate([c for c in conds if c in tab.columns]):
        ax.bar(x + (i - (len(conds) - 1) / 2) * ancho, tab[c], ancho * 0.9, color=COLOR_CONDICION[c],
               label=NOMBRE_CONDICION[c])
    ax.set_xticks(x, tab.index)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Completitud del resumen (%)')
    ax.legend(ncol=len(conds), loc='upper center', bbox_to_anchor=(0.5, 1.14))
    fig.savefig(comun.ruta(comun.DIR_FIGURAS, 'fig_a3_equidad_segmentos.png'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='gemini')
    args = ap.parse_args()
    registros = comun.leer_jsonl(comun.ruta(comun.DIR_RESULTADOS, f"a_respuestas_{args.llm.replace(':', '_')}.jsonl"))
    if not registros:
        raise SystemExit('No hay respuestas: ejecuta antes a2_ejecuta_estrategias.py')

    df = tabla_respuestas(registros)
    df.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_metricas_por_respuesta.csv'), index=False)

    res = resumen_por(df, 'condicion').reindex([c for c in CONDICIONES if c in set(df['condicion'])])
    res['estabilidad_resumen'] = (estabilidad(df) * 100).round(1)
    res.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_resumen_por_condicion.csv'))

    eq_seg = resumen_por(df, ['condicion', 'segmento'])
    eq_seg.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_equidad_por_segmento.csv'))
    resumen_por(df, ['condicion', 'situacion']).to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_equidad_por_situacion.csv'))
    pruebas = prueba_segmentos(df)
    pruebas.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_equidad_pruebas_kruskal.csv'), index=False)
    figuras(df, res)

    pd.set_option('display.width', 200)
    cols = ['n_respuestas', 'pct_error_api', 'pct_supera_controles', 'pct_supera_controles_original',
            'completitud_resumen', 'pct_referencia_temporal', 'completitud_oportunidades', 'pct_formato_correcto',
            'pct_precision_excesiva', 'caracteres_resumen', 'legibilidad_fh',
            'latencia_mediana_ms', 'estabilidad_resumen']
    print('RESUMEN POR CONDICIÓN (porcentajes)')
    print('  pct_supera_controles = reglas actuales; _original = reglas vigentes durante el experimento')
    print(res[cols].T.to_string())
    print('\nIncidencias de los controles con las reglas actuales (número):')
    print(res[['incidencias_cifra', 'incidencias_contenido', 'incidencias_estructura',
               'incidencias_longitud']].to_string())
    if not pruebas.empty:
        print('\nEquidad entre segmentos (Kruskal-Wallis sobre medias por usuario; p < 0,05 indicaría diferencias).')
        print('Las filas «_vs_plantilla» aíslan el efecto del LLM del contenido de cada situación:')
        print(pruebas.to_string(index=False))
    print(f'\nTablas y figuras guardadas en {comun.DIR_RESULTADOS}')


if __name__ == '__main__':
    main()
