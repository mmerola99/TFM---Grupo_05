"""
Experimento A, paso 5: análisis de la evaluación humana.

Lee las hojas rellenadas (evaluacion_humana/evaluacion_evaluador_*.xlsx),
las une con la clave y calcula:
  - media y desviación típica por condición y criterio;
  - prueba de Friedman entre las 4 condiciones (bloques = usuarios; se usa
    la media de los evaluadores de cada texto) y Wilcoxon de cada
    estrategia frente a la plantilla, con corrección de Holm;
  - acuerdo entre evaluadores: kappa de Cohen ponderada (cuadrática) por
    pares y porcentaje de coincidencia con ±1 punto.

Uso:  python a5_analiza_evaluacion_humana.py
Salidas (resultados/): a_humana_puntuaciones.csv, a_humana_resumen.csv,
  a_humana_pruebas.csv, a_humana_acuerdo.csv, a_humana_comentarios.csv,
  figuras/fig_a4_evaluacion_humana.png
"""
import glob
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

import comun
import config_experimentos as C
from comun import CONDICIONES, COLOR_CONDICION, NOMBRE_CONDICION

CRITERIOS = list(C.CRITERIOS_HUMANOS)


def leer_hojas():
    filas, avisos = [], []
    for ruta in sorted(glob.glob(comun.ruta(comun.DIR_EVALUACION, 'evaluacion_evaluador_*.xlsx'))):
        evaluador = re.search(r'evaluador_(\d+)', os.path.basename(ruta)).group(1)
        df = pd.read_excel(ruta, sheet_name='Evaluación')
        df.columns = ['codigo', 'texto'] + CRITERIOS + ['observaciones']
        for c in CRITERIOS:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            fuera = df[c].notna() & ~df[c].isin([1, 2, 3, 4, 5])
            if fuera.any():
                avisos.append(f'evaluador {evaluador}: valores fuera de 1-5 en {c} (se ignoran)')
                df.loc[fuera, c] = np.nan
        vacias = df[CRITERIOS].isna().all(axis=1).sum()
        if vacias == len(df):
            avisos.append(f'evaluador {evaluador}: hoja sin rellenar (se omite)')
            continue
        if vacias:
            avisos.append(f'evaluador {evaluador}: {vacias} textos sin puntuar')
        df['evaluador'] = evaluador
        filas.append(df.drop(columns='texto'))
    return (pd.concat(filas) if filas else pd.DataFrame()), avisos


def holm(pvalores):
    orden = np.argsort(pvalores)
    m, ajustados, maximo = len(pvalores), np.empty(len(pvalores)), 0.0
    for k, i in enumerate(orden):
        maximo = max(maximo, min(1.0, (m - k) * pvalores[i]))
        ajustados[i] = maximo
    return ajustados


def main():
    punt, avisos = leer_hojas()
    for a in avisos:
        print('AVISO:', a)
    if punt.empty:
        raise SystemExit('No hay hojas rellenadas en evaluacion_humana/.')
    clave = pd.read_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_clave_evaluacion.csv'))
    df = punt.merge(clave, on='codigo', how='left')
    df.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_humana_puntuaciones.csv'), index=False)
    n_eval = df['evaluador'].nunique()

    # Resumen por condición y criterio
    largo = df.melt(id_vars=['codigo', 'evaluador', 'user_id', 'condicion'], value_vars=CRITERIOS,
                    var_name='criterio', value_name='puntuacion').dropna(subset=['puntuacion'])
    res = largo.groupby(['condicion', 'criterio'])['puntuacion'].agg(['mean', 'std', 'count']).round(2)
    res = res.rename(columns={'mean': 'media', 'std': 'desv_tipica', 'count': 'n'})
    tabla = res['media'].unstack('criterio')[CRITERIOS].reindex([c for c in CONDICIONES if c in res.index.levels[0]])
    tabla['media_global'] = tabla.mean(axis=1).round(2)
    res.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_humana_resumen.csv'))

    # Pruebas: Friedman (4 condiciones) y Wilcoxon (cada estrategia vs plantilla)
    por_texto = largo.groupby(['user_id', 'condicion', 'criterio'])['puntuacion'].mean().reset_index()
    pruebas = []
    for crit in CRITERIOS:
        m = por_texto[por_texto['criterio'] == crit].pivot(index='user_id', columns='condicion',
                                                           values='puntuacion').dropna()
        if len(m) >= 3 and m.shape[1] == len(CONDICIONES):
            chi, p = stats.friedmanchisquare(*[m[c] for c in CONDICIONES])
            pruebas.append({'criterio': crit, 'prueba': 'Friedman (4 condiciones)', 'estadistico': round(chi, 2),
                            'p_valor': round(p, 4), 'p_holm': None, 'n_usuarios': len(m)})
            ps, filas = [], []
            for cond in [c for c in CONDICIONES if c != 'plantilla']:
                dif = m[cond] - m['plantilla']
                if (dif != 0).any():
                    w, p = stats.wilcoxon(m[cond], m['plantilla'])
                else:
                    w, p = 0.0, 1.0
                filas.append({'criterio': crit, 'prueba': f'Wilcoxon {cond} vs plantilla',
                              'estadistico': round(w, 2), 'p_valor': round(p, 4), 'n_usuarios': len(m),
                              'diferencia_media': round(dif.mean(), 2)})
                ps.append(p)
            for f, pa in zip(filas, holm(np.array(ps))):
                f['p_holm'] = round(pa, 4)
            pruebas += filas
    pruebas = pd.DataFrame(pruebas)
    pruebas.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_humana_pruebas.csv'), index=False)

    # Acuerdo entre evaluadores
    acuerdo = []
    for crit in CRITERIOS:
        m = df.pivot_table(index='codigo', columns='evaluador', values=crit)
        for a, b in combinations(m.columns, 2):
            par = m[[a, b]].dropna()
            if len(par) >= 5 and par[a].nunique() > 1 and par[b].nunique() > 1:
                acuerdo.append({'criterio': crit, 'par': f'{a}-{b}', 'n': len(par),
                                'kappa_ponderada': round(cohen_kappa_score(par[a].astype(int), par[b].astype(int),
                                                                           weights='quadratic'), 3),
                                'pct_acuerdo_pm1': round(((par[a] - par[b]).abs() <= 1).mean() * 100, 1)})
    acuerdo = pd.DataFrame(acuerdo)
    acuerdo.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_humana_acuerdo.csv'), index=False)

    com = df.dropna(subset=['observaciones'])[['codigo', 'evaluador', 'condicion', 'user_id', 'observaciones']]
    com.sort_values(['condicion', 'codigo']).to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_humana_comentarios.csv'),
                                                    index=False)

    # Figura
    plt = comun.estilo_figuras()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    conds = list(tabla.index)
    ancho = 0.8 / len(conds)
    x = np.arange(len(CRITERIOS))
    for i, c in enumerate(conds):
        ax.bar(x + (i - (len(conds) - 1) / 2) * ancho, tabla.loc[c, CRITERIOS], ancho * 0.9,
               color=COLOR_CONDICION[c], label=NOMBRE_CONDICION[c])
    ax.set_xticks(x, [c.capitalize() for c in CRITERIOS])
    ax.set_ylim(0, 5.2)
    ax.set_ylabel(f'Puntuación media (1-5), {n_eval} evaluadores')
    ax.legend(ncol=len(conds), loc='upper center', bbox_to_anchor=(0.5, 1.14))
    fig.savefig(comun.ruta(comun.DIR_FIGURAS, 'fig_a4_evaluacion_humana.png'))
    plt.close(fig)

    pd.set_option('display.width', 200)
    print(f'\nEvaluadores: {n_eval} | textos: {df["codigo"].nunique()}')
    print('\nPUNTUACIÓN MEDIA POR CONDICIÓN (1-5)')
    print(tabla.to_string())
    if not pruebas.empty:
        print('\nPRUEBAS (p < 0,05 indica diferencia; muestra pequeña: resultados orientativos)')
        print(pruebas.to_string(index=False))
    if not acuerdo.empty:
        print('\nACUERDO ENTRE EVALUADORES (media de los pares)')
        print(acuerdo.groupby('criterio')[['kappa_ponderada', 'pct_acuerdo_pm1']].mean().round(2).to_string())
    print(f'\nComentarios libres: {len(com)} (resultados/a_humana_comentarios.csv)')


if __name__ == '__main__':
    main()
