"""
Experimento A, paso 3b: detalle de las incidencias y de los problemas de formato.

Complementa a a3: muestra QUÉ ha bloqueado cada control (la palabra o la
cifra concreta) y qué fallos de formato aparecen, con ejemplos. Sirve para
distinguir errores reales del LLM de posibles falsos positivos de los
controles.

Uso:  python a3b_detalle_incidencias.py [--llm gemini]
Salidas: resultados/a_detalle_incidencias.csv, resultados/a_detalle_formato.csv
"""
import argparse
import re
from collections import Counter

import pandas as pd

import comun
from a3_evalua_automatico import controles_actuales
from metricas_texto import RE_DECIMAL_INGLES, RE_EUROS_1_DECIMAL, RE_PCT_2_DECIMALES, textos, tipo_incidencia


def texto_campo(narrativa, campo):
    """'resumen' | 'oportunidades[1].descripcion' | 'senales[0].mensaje' -> texto."""
    m = re.fullmatch(r'(\w+)(?:\[(\d+)\]\.(\w+))?', campo.strip())
    if not m:
        return ''
    if m.group(2) is None:
        return narrativa.get(m.group(1), '') or ''
    lista = narrativa.get(m.group(1)) or []
    i = int(m.group(2))
    return (lista[i].get(m.group(3), '') if i < len(lista) else '') or ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='gemini')
    args = ap.parse_args()
    registros = comun.leer_jsonl(comun.ruta(comun.DIR_RESULTADOS, f"a_respuestas_{args.llm.replace(':', '_')}.jsonl"))
    llm = [r for r in registros if r['condicion'] != 'plantilla' and r['narrativa_llm'] is not None]

    # Resumen: incidencias registradas durante el experimento frente a las
    # que quedan con las reglas actuales de los controles
    orig = Counter((r['condicion'], tipo_incidencia(i)) for r in llm for i in r['incidencias'])
    actuales = {id(r): controles_actuales(r) for r in llm}
    act = Counter((r['condicion'], tipo_incidencia(i)) for r in llm for i in actuales[id(r)])
    print('INCIDENCIAS: reglas del experimento -> reglas actuales')
    for clave in sorted(set(orig) | set(act)):
        print(f"  {clave[0]:<11} {clave[1]:<20} {orig.get(clave, 0):>3} -> {act.get(clave, 0):>3}")
    print()

    # Detalle de las incidencias con las reglas actuales
    filas = []
    for r in llm:
        for inc in actuales[id(r)]:
            m = re.search(r"'([^']+)'|\(([^)]+)\)", inc)
            elemento = (m.group(1) or m.group(2)) if m else ''
            campo = inc.split(':')[0]
            texto = texto_campo(r['narrativa_llm'], campo)
            pos = texto.find(elemento) if elemento else -1
            contexto = texto[max(0, pos - 60):pos + len(elemento) + 40] if pos >= 0 else ''
            filas.append({'condicion': r['condicion'], 'user_id': r['user_id'], 'repeticion': r['repeticion'],
                          'tipo': tipo_incidencia(inc), 'campo': campo, 'elemento': elemento,
                          'contexto': contexto.replace('\n', ' '), 'incidencia': inc})
    inc = pd.DataFrame(filas)
    inc.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_detalle_incidencias.csv'), index=False)

    print('DETALLE CON LAS REGLAS ACTUALES: elementos más frecuentes')
    for (cond, tipo), g in inc.groupby(['condicion', 'tipo']) if not inc.empty else []:
        top = Counter(g['elemento']).most_common(6)
        campos = Counter(g['campo'].str.replace(r'\[\d+\]', '', regex=True)).most_common(3)
        print(f"\n  {cond} / {tipo}: {len(g)} incidencias en {g[['user_id', 'repeticion']].drop_duplicates().shape[0]} respuestas")
        print(f"    elementos: {', '.join(f'{e!r} x{n}' for e, n in top)}")
        print(f"    campos:    {', '.join(f'{c} x{n}' for c, n in campos)}")
        for c in g['contexto'].loc[g['contexto'] != ''].drop_duplicates().head(3):
            print(f"    «…{c}…»")

    # Problemas de formato, con ejemplos
    patrones = {'decimal_ingles': RE_DECIMAL_INGLES, 'euros_1_decimal': RE_EUROS_1_DECIMAL,
                'pct_2_decimales': RE_PCT_2_DECIMALES}
    filas = []
    for r in llm:
        todo = ' '.join(textos(r['narrativa_llm']))
        for nombre, patron in patrones.items():
            for m in patron.finditer(todo):
                ini = max(0, m.start() - 35)
                filas.append({'condicion': r['condicion'], 'user_id': r['user_id'], 'repeticion': r['repeticion'],
                              'problema': nombre, 'encontrado': m.group(0),
                              'contexto': todo[ini:m.end() + 25].replace('\n', ' ')})
    fmt = pd.DataFrame(filas)
    fmt.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_detalle_formato.csv'), index=False)

    print('\n\nPROBLEMAS DE FORMATO (respuestas afectadas y ejemplos)')
    if fmt.empty:
        print('  Ninguno.')
    for (cond, prob), g in fmt.groupby(['condicion', 'problema']) if not fmt.empty else []:
        n = g[['user_id', 'repeticion']].drop_duplicates().shape[0]
        print(f"\n  {cond} / {prob}: {n} respuestas de 90")
        for c in g['contexto'].drop_duplicates().head(3):
            print(f"    «…{c}…»")
    print(f'\nDetalle guardado en resultados/a_detalle_incidencias.csv y a_detalle_formato.csv')


if __name__ == '__main__':
    main()
