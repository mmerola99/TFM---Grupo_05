"""
Experimento A, paso 4: hojas de evaluación humana (a ciegas).

Selecciona USUARIOS_EVALUACION_HUMANA usuarios de la muestra (equilibrados
por situación) y, para cada uno, 4 textos: zero-shot, few-shot, encadenado
(la primera repetición que superó los controles, es decir, lo que el
usuario habría visto) y la plantilla. Cada texto recibe un código neutro
(T01, T02...). Todos los evaluadores valoran los mismos textos, cada uno en
un orden aleatorio distinto, sin saber qué condición generó cada texto.

Uso:  python a4_genera_hojas_evaluacion.py [--evaluadores 3] [--llm gemini]
Salidas:
  evaluacion_humana/evaluacion_evaluador_<n>.xlsx   (para enviar)
  resultados/a_clave_evaluacion.csv                 (NO enviar a los evaluadores)
"""
import argparse
import random

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

import comun
import config_experimentos as C
from comun import CONDICIONES

FUENTE = 'Arial'
AMARILLO = PatternFill('solid', fgColor='FFF2CC')
GRIS = PatternFill('solid', fgColor='EDEDED')
BORDE = Border(*(Side(style='thin', color='BFBFBF'),) * 4)
CATEGORIA = {'vivienda': 'vivienda', 'alimentacion': 'alimentación', 'transporte': 'transporte', 'ocio': 'ocio',
             'salud': 'salud', 'educacion': 'educación', 'otros': 'otros gastos'}


def texto_pantalla(n):
    partes = [n['resumen']]
    for s in n.get('senales', []):
        partes.append(f"⚠ Aviso: {s['mensaje']}")
    for o in n.get('oportunidades', []):
        partes.append(f"💡 {o['titulo']}: {o['descripcion']}")
    return '\n\n'.join(partes)


def seleccionar(registros, n_usuarios):
    df = pd.DataFrame(registros)
    validos = df[(df['condicion'] == 'plantilla') | (df['origen_texto'] == 'llm')]
    elegible = validos.groupby('user_id')['condicion'].nunique()
    usuarios = elegible[elegible == len(CONDICIONES)].index
    info = df.drop_duplicates('user_id').set_index('user_id').loc[usuarios, ['segmento', 'situacion']]
    # Reparto equilibrado por situación (ronda entre situaciones)
    rng = random.Random(C.SEMILLA)
    grupos = {s: rng.sample(sorted(g.index.tolist()), len(g)) for s, g in info.groupby('situacion')}
    elegidos = []
    while len(elegidos) < n_usuarios and any(grupos.values()):
        for s in sorted(grupos):
            if grupos[s] and len(elegidos) < n_usuarios:
                elegidos.append(grupos[s].pop())
    items = []
    for uid in elegidos:
        for cond in CONDICIONES:
            r = validos[(validos['user_id'] == uid) & (validos['condicion'] == cond)].sort_values('repeticion').iloc[0]
            items.append({'user_id': uid, 'segmento': r['segmento'], 'situacion': r['situacion'],
                          'condicion': cond, 'repeticion': int(r['repeticion']),
                          'texto': texto_pantalla(r['narrativa_llm'])})
    rng.shuffle(items)
    for i, it in enumerate(items, start=1):
        it['codigo'] = f"T{i:02d}"
    return items


def ajustar_impresion(ws, horizontal=True):
    ws.page_setup.orientation = 'landscape' if horizontal else 'portrait'
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def celda(ws, ref, valor, negrita=False, tam=10, relleno=None, envolver=True):
    c = ws[ref]
    c.value = valor
    c.font = Font(name=FUENTE, bold=negrita, size=tam)
    c.alignment = Alignment(wrap_text=envolver, vertical='top')
    if relleno:
        c.fill = relleno
    return c


def hoja_instrucciones(wb, n_textos):
    ws = wb.active
    ws.title = 'Instrucciones'
    ws.column_dimensions['A'].width = 24
    ws.column_dimensions['B'].width = 95
    ajustar_impresion(ws, horizontal=False)
    celda(ws, 'A1', 'Evaluación de los textos del Asesor IA (AFILC)', negrita=True, tam=13, envolver=False)
    filas = [
        ('Qué vas a evaluar',
         f'{n_textos} textos que la aplicación mostraría a un usuario en la pantalla «Asesor IA»: un resumen de '
         'su previsión de ahorro para el mes siguiente y, si procede, avisos y oportunidades de ahorro. '
         'Los usuarios y las cifras son sintéticos.'),
        ('Qué NO tienes que evaluar',
         'Si las cifras son correctas: eso ya se comprueba automáticamente. Valora solo cómo está escrito el texto.'),
        ('Cómo hacerlo',
         'En la hoja «Evaluación», lee cada texto y puntúa los 4 criterios de 1 a 5 en las celdas amarillas. '
         'Si algo te parece erróneo, confuso o inadecuado, escríbelo en la última columna. '
         'Unos 30 segundos por texto. No intentes adivinar cómo se ha generado cada texto.'),
        ('Al terminar', 'Guarda el archivo sin cambiarle el nombre y devuélvelo a quien te lo envió.'),
    ]
    fila = 3
    for a, b in filas:
        celda(ws, f'A{fila}', a, negrita=True)
        celda(ws, f'B{fila}', b)
        ws.row_dimensions[fila].height = 15 * max(1, len(b) // 95 + 1)
        fila += 1
    fila += 1
    celda(ws, f'A{fila}', 'Criterios', negrita=True, tam=11)
    fila += 1
    for clave, desc in C.CRITERIOS_HUMANOS.items():
        celda(ws, f'A{fila}', clave.capitalize(), negrita=True)
        celda(ws, f'B{fila}', desc)
        fila += 1
    fila += 1
    celda(ws, f'A{fila}', 'Escala (para los 4 criterios)', negrita=True, tam=11)
    fila += 1
    for k, v in C.ESCALA.items():
        celda(ws, f'A{fila}', k)
        celda(ws, f'B{fila}', v)
        fila += 1
    fila += 1
    celda(ws, f'A{fila}', 'Ejemplo de fila rellenada (texto ficticio)', negrita=True, tam=11)
    fila += 1
    ejemplo = [('Código', 'T00'),
               ('Texto', 'Para marzo prevemos que ahorres 120,00 €, el 5 % de tus ingresos. Reducir un poco '
                         'el ocio te acercaría a tu objetivo.'),
               ('Claridad', 5), ('Utilidad', 4), ('Tono', 4), ('Naturalidad', 3),
               ('Observaciones', 'Correcto, aunque un poco seco.')]
    for a, b in ejemplo:
        celda(ws, f'A{fila}', a, negrita=True)
        celda(ws, f'B{fila}', b, relleno=GRIS)
        fila += 1


def hoja_evaluacion(wb, items):
    ws = wb.create_sheet('Evaluación')
    cab = ['Código', 'Texto mostrado al usuario'] + [c.capitalize() for c in C.CRITERIOS_HUMANOS] + \
          ['Observaciones (opcional)']
    anchos = [9, 80, 11, 11, 11, 13, 40]
    for j, (t, w) in enumerate(zip(cab, anchos), start=1):
        c = ws.cell(row=1, column=j, value=t)
        c.font = Font(name=FUENTE, bold=True, size=10)
        c.fill = GRIS
        c.border = BORDE
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = 'C2'
    dv = DataValidation(type='whole', operator='between', formula1='1', formula2='5', allow_blank=True,
                        showErrorMessage=True, errorTitle='Valor no válido',
                        error='Escribe un número entero del 1 al 5.')
    ws.add_data_validation(dv)
    for i, it in enumerate(items, start=2):
        cod = ws.cell(row=i, column=1, value=it['codigo'])
        cod.font = Font(name=FUENTE, bold=True, size=10)
        cod.alignment = Alignment(vertical='top')
        t = ws.cell(row=i, column=2, value=it['texto'])
        t.font = Font(name=FUENTE, size=10)
        t.alignment = Alignment(wrap_text=True, vertical='top')
        for j in range(3, 8):
            c = ws.cell(row=i, column=j)
            c.fill = AMARILLO
            c.font = Font(name=FUENTE, size=10)
            c.alignment = Alignment(horizontal='center', vertical='top', wrap_text=(j == 7))
            if j <= 6:
                dv.add(c)
        for j in range(1, 8):
            ws.cell(row=i, column=j).border = BORDE
        lineas = sum(max(1, len(p) // 95 + 1) for p in it['texto'].split('\n'))
        ws.row_dimensions[i].height = min(400, 13 * lineas + 4)
    ws.print_title_rows = '1:1'
    ajustar_impresion(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evaluadores', type=int, default=C.N_EVALUADORES)
    ap.add_argument('--usuarios', type=int, default=C.USUARIOS_EVALUACION_HUMANA)
    ap.add_argument('--llm', default='gemini')
    args = ap.parse_args()

    registros = comun.leer_jsonl(comun.ruta(comun.DIR_RESULTADOS, f"a_respuestas_{args.llm.replace(':', '_')}.jsonl"))
    if not registros:
        raise SystemExit('No hay respuestas: ejecuta antes a2_ejecuta_estrategias.py')
    items = seleccionar(registros, args.usuarios)
    if not items:
        raise SystemExit('Ningún usuario tiene un texto válido en las 4 condiciones.')

    clave = pd.DataFrame(items).drop(columns='texto')[['codigo', 'user_id', 'segmento', 'situacion', 'condicion',
                                                      'repeticion']]
    clave.to_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_clave_evaluacion.csv'), index=False)

    for e in range(1, args.evaluadores + 1):
        orden = items[:]
        random.Random(C.SEMILLA + e).shuffle(orden)
        wb = Workbook()
        hoja_instrucciones(wb, len(orden))
        hoja_evaluacion(wb, orden)
        wb.active = 1
        wb.save(comun.ruta(comun.DIR_EVALUACION, f'evaluacion_evaluador_{e}.xlsx'))

    n_users = clave['user_id'].nunique()
    print(f'{len(items)} textos ({n_users} usuarios x {len(CONDICIONES)} condiciones) por evaluador.')
    print(f'Hojas creadas en {comun.DIR_EVALUACION}: evaluacion_evaluador_1..{args.evaluadores}.xlsx')
    print('Clave (no enviar a los evaluadores): resultados/a_clave_evaluacion.csv')


if __name__ == '__main__':
    main()
