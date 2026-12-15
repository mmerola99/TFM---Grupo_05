"""
Registro de modelos entrenados.

[v2-evolucion] Nuevo en la fase de evolución. El entrenamiento offline
(04_modelos_predictivos/) guarda aquí cada modelo junto con todo lo que hace
falta para usarlo en el servicio ms-ai-coach sin volver a entrenar:
escalador, lista de variables, variables transformadas con log1p, umbral de
ahorro, etc. Cada modelo va acompañado de una ficha (model card) en JSON con
su versión, métricas de test y limitaciones conocidas.

Estructura:
    models/<nombre>.joblib            objeto del modelo y su preprocesamiento
    models/<nombre>.model_card.json   ficha legible del modelo
"""
import json
import os
import platform
import warnings
from datetime import datetime, timezone

import joblib
import sklearn

DIR_MODELOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
VERSION_REGISTRO = '2.0.0'


def guardar_modelo(nombre, artefacto, ficha, dir_modelos=DIR_MODELOS):
    """Guarda el artefacto (dict con el modelo y su preprocesamiento) y su
    ficha. Añade automáticamente a la ficha la fecha, la versión de
    scikit-learn y la de Python. Devuelve la ruta del .joblib."""
    os.makedirs(dir_modelos, exist_ok=True)
    ruta_modelo = os.path.join(dir_modelos, f'{nombre}.joblib')
    joblib.dump(artefacto, ruta_modelo)

    ficha = dict(ficha)
    ficha.setdefault('nombre', nombre)
    ficha['version_registro'] = VERSION_REGISTRO
    ficha['fecha_entrenamiento'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    ficha['entorno'] = {'scikit_learn': sklearn.__version__,
                        'python': platform.python_version()}
    ficha['archivo'] = os.path.basename(ruta_modelo)
    with open(os.path.join(dir_modelos, f'{nombre}.model_card.json'), 'w', encoding='utf-8') as f:
        json.dump(ficha, f, indent=2, ensure_ascii=False, default=str)
    return ruta_modelo


def cargar_modelo(nombre, dir_modelos=DIR_MODELOS):
    """Carga un modelo del registro. Devuelve (artefacto, ficha). Avisa si
    la versión de scikit-learn actual no coincide con la de entrenamiento."""
    ruta_modelo = os.path.join(dir_modelos, f'{nombre}.joblib')
    ruta_ficha = os.path.join(dir_modelos, f'{nombre}.model_card.json')
    if not os.path.exists(ruta_modelo):
        raise FileNotFoundError(
            f"No existe el modelo '{nombre}' en {dir_modelos}. "
            "Ejecuta antes 04_modelos_predictivos/modelos_predictivos.py "
            "y segmentacion_usuarios.py para generarlo.")
    artefacto = joblib.load(ruta_modelo)
    ficha = {}
    if os.path.exists(ruta_ficha):
        with open(ruta_ficha, encoding='utf-8') as f:
            ficha = json.load(f)
        v_entreno = ficha.get('entorno', {}).get('scikit_learn')
        if v_entreno and v_entreno != sklearn.__version__:
            warnings.warn(f"Modelo '{nombre}' entrenado con scikit-learn {v_entreno}; "
                          f"versión actual {sklearn.__version__}.")
    return artefacto, ficha
