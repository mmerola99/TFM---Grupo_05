"""
afilc_core — Núcleo compartido de AI Financial Life Coach.

[v2-evolucion] Paquete creado en la fase de evolución del TFM (entrega 4).
Contiene la lógica que deben compartir el entrenamiento offline
(04_modelos_predictivos/) y el microservicio ms-ai-coach (06_ms_ai_coach/):

  - preprocesamiento.py : codificación de 'perfil' y transformación log1p
  - features.py         : variables rezagadas (anti-leakage) y fila de proyección T+1
  - xai.py              : explicación local de una predicción lineal
  - prescriptivo.py     : reglas de la capa prescriptiva
  - segmentacion.py     : perfil comportamental por usuario para K-Means
  - registro.py         : guardado y carga de modelos entrenados (+ ficha del modelo)

Las funciones se han trasladado desde los scripts de la Asignatura 7 sin
cambiar su lógica: un único código para entrenar y para servir evita que el
modelo reciba en producción datos calculados de forma distinta a los de
entrenamiento (training-serving skew).
"""
__version__ = "2.0.0"
