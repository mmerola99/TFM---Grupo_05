"""
Utilidades comunes de los experimentos de IA (07_experimentos_ia).

- Hace importable el servicio `06_ms_ai_coach` (paquete `app`) y, a través
  de él, `afilc_core`. Los experimentos usan exactamente el mismo código que
  el servicio: mismos HECHOS, mismos prompts, mismos controles.
- Lectura y escritura incremental en JSON Lines (permite interrumpir un
  experimento y reanudarlo sin repetir llamadas al LLM).
"""
import json
import os
import sys
import warnings

DIR_EXPERIMENTOS = os.path.dirname(os.path.abspath(__file__))
RAIZ_REPO = os.path.dirname(DIR_EXPERIMENTOS)
DIR_SERVICIO = os.path.join(RAIZ_REPO, '06_ms_ai_coach')
DIR_RESULTADOS = os.path.join(DIR_EXPERIMENTOS, 'resultados')
DIR_FIGURAS = os.path.join(DIR_RESULTADOS, 'figuras')
DIR_EVALUACION = os.path.join(DIR_EXPERIMENTOS, 'evaluacion_humana')
DIR_DATOS = os.path.join(RAIZ_REPO, 'data', 'clean')

if DIR_SERVICIO not in sys.path:
    sys.path.insert(0, DIR_SERVICIO)

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='Modelo .* entrenado con scikit-learn')

for _d in (DIR_RESULTADOS, DIR_FIGURAS, DIR_EVALUACION):
    os.makedirs(_d, exist_ok=True)

# Condiciones comparadas: las 3 estrategias de prompt y la plantilla
# determinista como línea base.
CONDICIONES = ('zero_shot', 'few_shot', 'encadenado', 'plantilla')
NOMBRE_CONDICION = {'zero_shot': 'Zero-shot', 'few_shot': 'Few-shot',
                    'encadenado': 'Encadenado', 'plantilla': 'Plantilla (base)'}

# Colores fijos por condición (paleta categórica validada; el color sigue a
# la condición en todas las figuras).
COLOR_CONDICION = {'zero_shot': '#257de0', 'few_shot': '#f47230',
                   'encadenado': '#00b894', 'plantilla': '#f2a600'}
COLOR_TEXTO, COLOR_TEXTO_2, COLOR_REJILLA = '#191919', '#666666', '#e6e6e6'


def ruta(*partes):
    return os.path.join(*partes)


def leer_jsonl(ruta_archivo):
    if not os.path.exists(ruta_archivo):
        return []
    with open(ruta_archivo, encoding='utf-8') as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def anadir_jsonl(ruta_archivo, registro):
    with open(ruta_archivo, 'a', encoding='utf-8') as f:
        f.write(json.dumps(registro, ensure_ascii=False, default=str) + '\n')


def estilo_figuras():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': COLOR_REJILLA,
        'axes.labelcolor': COLOR_TEXTO_2, 'xtick.color': COLOR_TEXTO_2, 'ytick.color': COLOR_TEXTO_2,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y',
        'grid.color': COLOR_REJILLA, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
    })
    return plt
