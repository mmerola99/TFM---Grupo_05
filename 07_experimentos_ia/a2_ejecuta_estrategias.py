"""
Experimento A, paso 2: ejecución de las 3 estrategias de prompt.

Para cada usuario de la muestra se construyen una sola vez los HECHOS (con
los modelos del registro, igual que el servicio) y se redacta el texto con:
  - zero_shot, few_shot y encadenado, REPETICIONES veces cada una, con una
    semilla distinta en cada repetición;
  - la plantilla determinista (línea base), una vez.
Cada respuesta se guarda en cuanto llega (JSON Lines). Si el script se
interrumpe o se agota la cuota de Gemini, al relanzarlo continúa donde se
quedó, sin repetir llamadas.

Uso:
  python a2_ejecuta_estrategias.py                  # Gemini (clave en 06_ms_ai_coach/.env)
  python a2_ejecuta_estrategias.py --llm mock       # prueba en seco, sin llamadas reales
  python a2_ejecuta_estrategias.py --max-llamadas 40   # trocear la ejecución
  python a2_ejecuta_estrategias.py --reintentar-errores   # repite solo las llamadas fallidas
                                                        # (red caída, PC en reposo...)
Salida: resultados/a_respuestas_<llm>.jsonl
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

import comun
import config_experimentos as C
from app.application.plantillas import narrativa_plantilla
from app.application.prompts import ESTRATEGIAS
from app.core.config import cargar_configuracion
from app.core.contenedor import crear_servicio

LLAMADAS_POR_ESTRATEGIA = {'zero_shot': 1, 'few_shot': 1, 'encadenado': 2}


def es_error_de_cuota(motivo: str) -> bool:
    m = (motivo or '').upper()
    return m.startswith('ERROR_LLM') and ('429' in m or 'RESOURCE_EXHAUSTED' in m or 'QUOTA' in m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='gemini', help='gemini | mock | mock:infiel')
    ap.add_argument('--max-llamadas', type=int, default=None, help='límite de llamadas en esta ejecución')
    ap.add_argument('--reintentar-errores', action='store_true',
                    help='elimina las respuestas con error de llamada (no las bloqueadas por los controles) '
                         'para volver a pedirlas')
    args = ap.parse_args()

    muestra = pd.read_csv(comun.ruta(comun.DIR_RESULTADOS, 'a_muestra_usuarios.csv'))
    salida = comun.ruta(comun.DIR_RESULTADOS, f"a_respuestas_{args.llm.replace(':', '_')}.jsonl")
    if args.reintentar_errores:
        # Un error de red no es un resultado de la estrategia: se repite la llamada.
        # Las respuestas bloqueadas por los controles SÍ son resultados y se conservan.
        todas = comun.leer_jsonl(salida)
        validas = [r for r in todas if r['condicion'] == 'plantilla' or r['narrativa_llm'] is not None]
        if len(validas) < len(todas):
            import shutil
            shutil.copy(salida, salida + '.bak')
            with open(salida, 'w', encoding='utf-8') as f:
                for r in validas:
                    f.write(__import__('json').dumps(r, ensure_ascii=False, default=str) + '\n')
        print(f'Respuestas con error eliminadas para reintentar: {len(todas) - len(validas)} '
              f'(copia de seguridad: {os.path.basename(salida)}.bak)')
    hechas = {(r['user_id'], r['condicion'], r['repeticion']) for r in comun.leer_jsonl(salida)}

    cfg = cargar_configuracion()
    print('Cargando datos y modelos...')
    servicio = crear_servicio(cfg, proveedor_llm=args.llm)
    llm = servicio.llm
    if hasattr(llm, 'pausa_s'):
        llm.pausa_s = max(llm.pausa_s, C.PAUSA_ENTRE_LLAMADAS_S)
    semilla_base = getattr(llm, 'seed', None) or C.SEMILLA

    pendientes = [(u, e, r) for u in muestra['user_id'] for e in ESTRATEGIAS for r in range(C.REPETICIONES)
                  if (int(u), e, r) not in hechas]
    n_llamadas = sum(LLAMADAS_POR_ESTRATEGIA[e] for _, e, _ in pendientes)
    print(f"Modelo: {llm.proveedor} / {llm.modelo} | respuestas ya guardadas: {len(hechas)} | "
          f"pendientes: {len(pendientes)} ({n_llamadas} llamadas)")

    info = muestra.set_index('user_id')
    llamadas = 0
    for uid in muestra['user_id']:
        uid = int(uid)
        _, _, _, _, hechos = servicio.preparar(uid)
        base = {'user_id': uid, 'segmento': info.loc[uid, 'segmento'], 'situacion': info.loc[uid, 'situacion'],
                'hechos': hechos}

        if (uid, 'plantilla', 0) not in hechas:
            n = narrativa_plantilla(hechos)
            comun.anadir_jsonl(salida, {**base, 'condicion': 'plantilla', 'repeticion': 0, 'modelo': 'plantilla',
                                        'semilla': None, 'origen_texto': 'plantilla', 'motivo': None,
                                        'incidencias': [], 'narrativa_llm': n, 'llamadas': [],
                                        'ts': datetime.now(timezone.utc).isoformat(timespec='seconds')})

        for estrategia in ESTRATEGIAS:
            for rep in range(C.REPETICIONES):
                if (uid, estrategia, rep) in hechas:
                    continue
                if args.max_llamadas is not None and llamadas + LLAMADAS_POR_ESTRATEGIA[estrategia] > args.max_llamadas:
                    print(f'\nLímite de {args.max_llamadas} llamadas alcanzado. Relanza el script para continuar.')
                    return
                if hasattr(llm, 'seed'):
                    llm.seed = semilla_base + rep
                t0 = time.perf_counter()
                narrativa, meta = servicio.narrar(hechos, estrategia, uid)
                llamadas += LLAMADAS_POR_ESTRATEGIA[estrategia]
                motivo = meta.get('motivo_plantilla')
                if es_error_de_cuota(motivo):
                    print(f'\nCuota de Gemini agotada ({motivo[:120]}).')
                    print('No se ha guardado esta respuesta. Espera (1 minuto si es el límite por minuto; '
                          'hasta mañana si es el diario) y relanza el script: continuará desde aquí.')
                    sys.exit(2)
                origen = meta['origen_texto']
                registro = {
                    **base, 'condicion': estrategia, 'repeticion': rep, 'modelo': meta.get('modelo'),
                    'semilla': getattr(llm, 'seed', None), 'origen_texto': origen, 'motivo': motivo,
                    'incidencias': meta.get('incidencias', []),
                    # Texto producido por el LLM (aunque no haya superado los controles):
                    # es lo que se evalúa. None si la llamada falló.
                    'narrativa_llm': narrativa if origen == 'llm' else meta.get('narrativa_llm'),
                    'llamadas': meta.get('llamadas', []),
                    'segundos': round(time.perf_counter() - t0, 1),
                    'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                }
                comun.anadir_jsonl(salida, registro)
                estado = 'OK ' if origen == 'llm' else ('ERR' if registro['narrativa_llm'] is None else 'CTL')
                print(f"  [{estado}] usuario {uid:>6} {estrategia:<10} rep {rep} "
                      f"({registro['segundos']} s){'' if origen == 'llm' else ' -> ' + str(motivo)[:70]}")

    total = len(comun.leer_jsonl(salida))
    print(f'\nTerminado. Respuestas guardadas: {total} en {salida}')


if __name__ == '__main__':
    main()
