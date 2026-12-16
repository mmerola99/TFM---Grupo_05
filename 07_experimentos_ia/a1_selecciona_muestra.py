"""
Experimento A, paso 1: selección de la muestra de usuarios.

Muestra estratificada por segmento K-Means (S0-S6) y por situación prevista
para el mes siguiente (resultado del Modelo 1-bis):
  - gastos_superan_ingresos (ahorro previsto negativo)
  - por_debajo_del_objetivo (tasa prevista inferior al umbral del 10,52 %)
  - objetivo_alcanzado
Así la comparación de estrategias cubre todos los tipos de usuario y se
puede comprobar si la calidad del texto cambia entre segmentos (equidad).

Uso:  python a1_selecciona_muestra.py
Salida: resultados/a_muestra_usuarios.csv
"""
import os

import pandas as pd

import comun
import config_experimentos as C
from app.core.config import cargar_configuracion


def situacion(fila):
    if fila['ahorro_predicho_mes_proyectado'] < 0:
        return 'gastos_superan_ingresos'
    if fila['perfil_ahorro_predicho'] == 'ahorro_insuficiente':
        return 'por_debajo_del_objetivo'
    return 'objetivo_alcanzado'


def main():
    datos = os.path.dirname(cargar_configuracion().ruta_dataset)
    kpi = pd.read_csv(os.path.join(datos, 'kpi_usuarios_proyeccion.csv'))
    seg = pd.read_csv(os.path.join(datos, 'metrics', 'segmentacion_usuarios.csv'), usecols=['user_id', 'cluster'])
    df = kpi.merge(seg, on='user_id', how='inner')
    df['situacion'] = df.apply(situacion, axis=1)
    df['segmento'] = 'S' + df['cluster'].astype(str)

    print('Usuarios con proyección por segmento y situación:')
    print(pd.crosstab(df['segmento'], df['situacion']).to_string(), '\n')

    # (Sin groupby.apply: en pandas recientes apply excluye las columnas de agrupación.)
    muestra = pd.concat([g.sample(min(len(g), C.USUARIOS_POR_CELDA), random_state=C.SEMILLA)
                         for _, g in df.groupby(['segmento', 'situacion'])])
    if len(muestra) > C.MAX_USUARIOS:
        # Se conserva al menos un usuario por celda y se recorta el resto al azar.
        primeros = muestra.groupby(['segmento', 'situacion']).head(1)
        resto = muestra.drop(primeros.index)
        muestra = pd.concat([primeros, resto.sample(max(C.MAX_USUARIOS - len(primeros), 0),
                                                    random_state=C.SEMILLA)])
    muestra = muestra.sort_values(['segmento', 'situacion', 'user_id'])
    cols = ['user_id', 'segmento', 'situacion', 'mes_proyectado', 'ahorro_predicho_mes_proyectado',
            'tasa_ahorro_predicha_pct', 'perfil_ahorro_predicho']
    salida = comun.ruta(comun.DIR_RESULTADOS, 'a_muestra_usuarios.csv')
    muestra[cols].to_csv(salida, index=False)

    print(f'Muestra: {len(muestra)} usuarios')
    print(pd.crosstab(muestra['segmento'], muestra['situacion'], margins=True, margins_name='Total').to_string())
    llamadas = len(muestra) * C.REPETICIONES * 4      # zero-shot 1 + few-shot 1 + encadenado 2
    minutos = llamadas * (C.PAUSA_ENTRE_LLAMADAS_S + 3) / 60
    print(f'\nLlamadas a Gemini previstas en el paso 2: {llamadas} '
          f'({C.REPETICIONES} repeticiones), unos {minutos:.0f} minutos.')
    print(f'Guardado: {salida}')


if __name__ == '__main__':
    main()
