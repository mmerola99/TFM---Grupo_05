# Evolución v2 — Registro de cambios (TFM, entrega 4)

Versión de referencia anterior: **tag Git `v1-asignatura8`** (Asignaturas 7 y 8).
Rama de trabajo: `evolucion-v2`. Todas las modificaciones del código llevan la marca `[v2-evolucion]`.

## Objetivo

Integrar los modelos ya desarrollados en la arquitectura final de la aplicación
(microservicio `ms-ai-coach`), con un único código para entrenar y para servir.

## Cambios

| Archivo | Tipo | Cambio |
|---|---|---|
| `afilc_core/` | Nuevo | Núcleo compartido: preprocesamiento, variables rezagadas, explicación local, reglas prescriptivas, perfil de segmentación y registro de modelos |
| `04_modelos_predictivos/modelos_predictivos.py` | Modificado | Las funciones reutilizables se importan de `afilc_core` (lógica sin cambios); al final se guardan los Modelos 1 y 2 en `models/` |
| `04_modelos_predictivos/segmentacion_usuarios.py` | Modificado | `construir_perfil_usuario()` se importa de `afilc_core`; al final se guarda el K-Means en `models/` |
| `04_modelos_predictivos/preprocesamiento.py` | Modificado | `codificar_perfil_onehot()` y `aplicar_log_transform()` se importan de `afilc_core` |
| `04_modelos_predictivos/verifica_equivalencia.py` | Nuevo | Comprueba que los resultados son idénticos a los de `v1-asignatura8` y que los modelos del registro reproducen las proyecciones, recomendaciones y segmentos |
| `models/` | Nuevo (generado) | Modelos entrenados (`.joblib`) y su ficha (`.model_card.json`) |
| `.gitignore` | Modificado | Excluye `.env` (claves) y los temporales de Tableau (`*.twbr`) |

## Decisiones congeladas con el modelo

Para que el servicio aplique a un usuario nuevo exactamente el mismo tratamiento
que a los datos de entrenamiento, se guardan con cada modelo las decisiones que
antes se recalculaban a partir de los datos en cada ejecución:

- variables transformadas con log1p (diagnóstico de asimetría);
- escalador ajustado en el conjunto de entrenamiento;
- umbral de ahorro adecuado (mediana, 10,52 %);
- límites de winsorización de la tasa de ahorro y renumeración de segmentos (S0 = menor ahorro).

## Verificación

Desde `04_modelos_predictivos/`:

- `python verifica_equivalencia.py` compara los resultados actuales con los del tag `v1-asignatura8`.
- `python verifica_equivalencia.py --referencia <carpeta>` compara con los resultados de otra ejecución (p. ej., el código del tag ejecutado en el mismo entorno).

El resultado esperado es **EQUIVALENTE**.

### Resultado (15/12/2026, Python 3.13.14, scikit-learn 1.9.0, dataset completo de 40.000 usuarios)

1. **Código v2 frente a código del tag, en el mismo entorno** (`git worktree` del tag
   `v1-asignatura8`, misma versión de Python y scikit-learn, mismo dataset):
   **EQUIVALENTE**. Los cinco archivos de resultados coinciden.
2. **Entrenamiento frente a servicio** (modelos de `models/` + `afilc_core`):
   **EQUIVALENTE**. Coinciden:
   - la proyección T+1 de 29.884 usuarios (diferencia máxima 0,0000 €);
   - el perfil predicho y la recomendación prescriptiva (0 distintas);
   - el segmento de 40.000 usuarios (100 %).
3. **Frente a los valores publicados en la entrega de la Asignatura 8**, generados en un entorno
   anterior cuya versión no quedó registrada:
   - Los modelos finales y los resultados por usuario coinciden:
     - Modelo 1: MAE 595,78 €, R² 0,1586;
     - Modelo 2: F1 0,6698;
     - Modelo 3, capa prescriptiva (9.285 usuarios) y segmentación (k = 7, silueta 0,6757).
   - Solo varían en la segunda cifra decimal algunos valores internos de la validación cruzada
     (`GroupKFold`) y el ensemble HGB:

     | Valor | Entrega A8 | Hoy (código v1 y código v2) |
     |---|---|---|
     | MAE CV de la primera configuración del Modelo 1 | 603,91 € | 603,92 € |
     | Coeficiente de `salario_roll3_log` en los pliegues | −812,0 ± 6,9 | −811,9 ± 12,3 |
     | MAE test del HGB | 562,87 € | 562,83 € |
     | F1 macro del HGB | 0,7216 | 0,7219 |

   El código del tag reproduce las mismas diferencias, de modo que se deben a la versión de
   las librerías y no a la refactorización. Por eso cada ficha de `models/` registra ahora las
   versiones de Python y scikit-learn.

En el repositorio se conservan los archivos de resultados de `data/clean/` de la entrega A8,
coherentes con las cifras citadas en la memoria.

## Fase 2: servicio `06_ms_ai_coach/`

Prototipo funcional del microservicio AI Coach de la arquitectura final (hexagonal, FastAPI, Gemini).
Ver `06_ms_ai_coach/README.md`.

- Aplica a cada usuario los modelos de `models/` con `afilc_core`, sin reentrenar.
- Calcula el Health Score (40/30/30), las señales de liquidez y las oportunidades de ahorro con
  reglas deterministas.
- Usa el LLM solo para redactar, con tres estrategias de prompt (zero-shot, few-shot y
  encadenado). Controles automáticos de fidelidad numérica, contenido y estructura; si fallan, se
  muestra una plantilla determinista.
- Tests: `python -m pytest` desde `06_ms_ai_coach/`. El test de integración comprueba, en una
  muestra de 300 usuarios, que el cálculo por usuario del servicio coincide con los resultados del
  entrenamiento: proyección, perfil, recomendación y segmento.

## Fase 3: experimentos de IA (`07_experimentos_ia/`)

Ver `07_experimentos_ia/README.md`.

- **Experimento A: comparación de estrategias de prompt.** Zero-shot, few-shot y encadenado, frente
  a la plantilla determinista, sobre una muestra estratificada por segmento y situación, con
  repeticiones. Incluye métricas automáticas, análisis de equidad y una evaluación humana a ciegas.
- **Experimento B:** contraste de H1 (clasificador de transacciones). Se añadirá en el siguiente
  paquete.
- **Cambios en el servicio:**
  - nuevo método público `ServicioCoach.preparar()`, para que los experimentos usen exactamente
    los mismos HECHOS que el servicio;
  - texto de la plantilla para el caso de colchón nulo (antes indicaba «unos 0,0 meses»).
- **Resultado del experimento A** (30 usuarios × 3 estrategias × 3 repeticiones + plantilla,
  `gemini-3.5-flash-lite`, 16-17/12/2026): ver `07_experimentos_ia/resultados/`.

### Análisis de errores de los controles (17/12/2026)

La revisión de los textos bloqueados identificó falsos positivos en dos controles. Se refinaron y
se recalcularon los resultados sobre las respuestas guardadas, sin nuevas llamadas al LLM. Se
conservan ambas versiones (`pct_supera_controles` y `pct_supera_controles_original`).

1. **Contenido prohibido.** «Invertir» se usa coloquialmente como «gastar» («el mes pasado
   invertiste 365,26 € en alimentación»): 11 bloqueos, todos en few-shot. Ahora la regla solo se
   activa si el verbo va seguido de un término financiero o del ahorro o el dinero del usuario.
2. **Fidelidad numérica.**
   - Se aceptaba solo el redondeo de Python (8,25 → 8,2) y no el habitual al alza (8,25 → 8,3),
     y se marcaba la escala de la puntuación («30 sobre 100»).
   - Ahora se acepta cualquier redondeo correcto a la precisión con que está escrita la cifra
     (media unidad del último decimal) y se excluye la escala.
   - Siguen bloqueándose los truncamientos (16,38 → 16,3) y las cifras recalculadas.

Superación de los controles, reglas originales → reglas actuales:

| Estrategia | Reglas originales | Reglas actuales |
|---|---|---|
| zero-shot | 80,0 % | 82,2 % |
| few-shot | 84,4 % | 97,8 % |
| encadenado | 84,4 % | 92,2 % |

Las incidencias restantes son cifras no fieles. Las que se han revisado son sobre todo
porcentajes truncados o recalculados: 17 en zero-shot, 3 en few-shot y 7 en encadenado.
