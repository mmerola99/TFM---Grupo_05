# 07_experimentos_ia — Experimentos de IA

Experimentos de la fase final del TFM con el servicio `06_ms_ai_coach`. Usan el mismo código del
servicio: mismos HECHOS, mismos prompts y mismos controles. Todos los parámetros del diseño están
en `config_experimentos.py`.

| Experimento | Pregunta | Estado |
|---|---|---|
| **A. Estrategias de prompt** | ¿Qué estrategia (zero-shot, few-shot o encadenada) redacta mejores textos del Asesor IA, y mejoran a una plantilla fija? | Este paquete |
| **B. Hipótesis H1** | ¿Generaliza el clasificador de transacciones (SGD) con etiquetas independientes y comercios no vistos? Comparación con reglas y con Gemini | Siguiente paquete |

## Experimento A: diseño

- **Muestra** (`a1`): usuarios estratificados por segmento K-Means (S0-S6) y por situación prevista
  (gastos superiores a los ingresos, por debajo del objetivo, objetivo alcanzado), con 2 usuarios
  por celda y un máximo de 30.
- **Condiciones** (`a2`): zero-shot, few-shot y encadenado, con 3 repeticiones por usuario y una
  semilla distinta en cada una. La plantilla determinista es la línea base. Para cada usuario,
  todas las condiciones reciben exactamente los mismos HECHOS.
- **Métricas automáticas** (`a3`, `metricas_texto.py`):
  - superación de los controles y tipo de incidencia;
  - completitud del resumen (cifras clave) y de las oportunidades;
  - referencia temporal correcta;
  - formato español de las cifras;
  - longitud y legibilidad (Fernández Huerta);
  - latencia, tokens y estabilidad entre repeticiones.
- **Equidad** (`a3`): las mismas métricas por segmento y por situación, con la prueba de
  Kruskal-Wallis entre segmentos.
- **Evaluación humana a ciegas** (`a4`, `a5`):
  - 10 usuarios × 4 condiciones = 40 textos por evaluador, con códigos neutros y un orden distinto
    para cada evaluador;
  - criterios: claridad, utilidad, tono y naturalidad (escala 1-5);
  - análisis: prueba de Friedman y prueba de Wilcoxon frente a la plantilla (corrección de Holm),
    más el acuerdo entre evaluadores (kappa ponderada).

## Cómo ejecutarlo

Desde la carpeta `07_experimentos_ia`. La clave de Gemini es la de `06_ms_ai_coach/.env`.

```
python a1_selecciona_muestra.py                 # muestra (segundos)
python a2_ejecuta_estrategias.py --llm mock     # prueba en seco, sin llamadas reales (opcional)
python a2_ejecuta_estrategias.py                # Gemini: unas 360 llamadas, alrededor de 1 hora
python a3_evalua_automatico.py                  # métricas, tablas y figuras
python a4_genera_hojas_evaluacion.py --evaluadores 3
#   -> enviar evaluacion_humana/evaluacion_evaluador_N.xlsx y recoger las hojas rellenadas
python a5_analiza_evaluacion_humana.py
```

**Sobre `a2`:**
- Guarda cada respuesta en cuanto llega. Si se interrumpe o se agota la cuota de Gemini, al
  relanzarlo continúa donde se quedó.
- `--max-llamadas N` permite trocear la ejecución.

**Sobre la evaluación humana:** la clave `resultados/a_clave_evaluacion.csv` no debe enviarse a los
evaluadores.

## Resultados

En `resultados/`:
- respuestas en bruto (`a_respuestas_gemini.jsonl`);
- métricas por respuesta;
- resumen por condición;
- equidad;
- evaluación humana.

Las figuras para la memoria están en `resultados/figuras/`.

## Limitaciones

- **Datos sintéticos y muestra pequeña:** las pruebas estadísticas son orientativas.
- **Métricas automáticas heurísticas:** la completitud se comprueba por presencia de cifras, y las
  sílabas para la legibilidad se estiman por grupos vocálicos. La fórmula de Fernández Huerta
  (1959) es una adaptación de la de Flesch; hay que verificar la referencia antes de citarla en la
  memoria.
- **LLM no determinista:** las repeticiones miden la variabilidad, pero no la eliminan. Los
  resultados corresponden al modelo y la fecha registrados en cada respuesta.
- **Evaluadores del propio equipo:** no son usuarios finales. La evaluación mide la calidad
  percibida del texto, no la aceptación de las recomendaciones (H2, fuera del alcance).
