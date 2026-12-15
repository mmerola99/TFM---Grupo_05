# 06_ms_ai_coach — Servicio AI Coach (prototipo funcional)

Implementación en Python del microservicio **`aicoach-ms-ai-coach`** definido en el diseño técnico
de la arquitectura final de la aplicación: arquitectura hexagonal, FastAPI y Gemini.

El servicio **no reentrena modelos**. Carga los modelos del registro `models/` y los aplica con el
mismo código del entrenamiento (`afilc_core`). El **LLM solo redacta**: todas las cifras y todas las
decisiones (qué señales, qué oportunidades, qué importes) proceden de los modelos y de reglas
deterministas, y un control automático verifica el texto antes de mostrarlo.

```
histórico ─► modelos (M1-bis, M2, prescriptivo, K-Means) ─► Health Score, señales, oportunidades
          ─► HECHOS ─► LLM (zero-shot | few-shot | encadenado) ─► controles ─► texto
                                                                     └─ si fallan ─► plantilla
```

## Estructura

| Capa | Carpeta | Contenido |
|---|---|---|
| Dominio | `app/domain/` | Entidades (`HealthScore`, `LiquiditySignal`, `SavingOpportunity`…), Health Score 40/30/30, reglas de señales, controles del texto (`guardrails.py`). Sin dependencias de modelos ni de Gemini |
| Aplicación | `app/application/` | Caso de uso `ServicioCoach`, puertos (`ports.py`), HECHOS para el LLM, prompts de las 3 estrategias y plantillas |
| Infraestructura | `app/infrastructure/` | Datos CSV, motor de modelos (`afilc_core` + `models/`), Gemini, LLM simulado, registro JSONL |
| Interfaces | `app/interfaces/` | API REST |
| Núcleo | `app/core/` | Configuración (`.env`) y ensamblado de dependencias |

## Endpoints

Las rutas siguen el diseño del microservicio. En el prototipo, sin autenticación, el usuario se
indica con la cabecera `X-User-Id` o con el parámetro `user_id`. En producción lo aporta el JWT
validado por el API Gateway.

| Método | Ruta | Contenido |
|---|---|---|
| GET | `/api/v1/ai/health-score` | Score 0-100 y etiqueta (Crítico / Regular / Saludable) |
| GET | `/api/v1/ai/health-score/detail` | Desglose de los 3 factores, explicación y consejos |
| GET | `/api/v1/ai/signals` | Señales de liquidez (máx. 2) |
| GET | `/api/v1/ai/recommendations` | Oportunidades de ahorro (máx. 3) o estado vacío |
| GET | `/api/v1/ai/advisor` | Pantalla Asesor IA completa (resumen, señales y oportunidades); parámetro `estrategia` |
| GET | `/api/v1/ai/diagnostico` | Resultados de los modelos (proyección, perfil, segmento, explicación local) |
| GET | `/health` | Estado del servicio, LLM y versiones de los modelos |

Las respuestas incluyen `trazabilidad`:
- `origen_texto`: `llm` o `plantilla`;
- la estrategia de prompt y el modelo usados;
- las incidencias de los controles.

**No implementado en el prototipo:** suscripciones, eventos Pub/Sub, persistencia en base de datos
y autenticación. El puerto `HistorialRepository` permite sustituir la lectura del CSV por la de
ms-finance sin cambiar el resto.

## Instalación y uso

Todos los comandos se lanzan desde la carpeta `06_ms_ai_coach`.

```
pip install -r requirements.txt
python -m pytest                        # tests (los de integración necesitan el dataset completo)
python scripts/demo_coach.py            # demostración en consola con el LLM simulado
uvicorn app.main:app --reload           # API en http://127.0.0.1:8000/docs
```

### Usar Gemini

1. Copia `.env.example` como `.env` y escribe tu clave en `GEMINI_API_KEY`. El archivo `.env` está
   excluido de Git.
2. `python scripts/00_test_conexion.py` comprueba la clave, lista los modelos disponibles y hace
   una llamada de prueba.
3. Cambia `COACH_LLM=gemini` en `.env`, o usa `python scripts/demo_coach.py --llm gemini --todas`.

## Decisiones de diseño

- **El LLM solo redacta.** Recibe únicamente los HECHOS: cifras ya calculadas y redondeadas, sin
  edad, perfil laboral ni identificador del usuario (minimización de datos).
- **No se narra la explicación local del Modelo 1-bis.** Con variables colineales (ingresos del mes
  anterior y media de 3 meses, r = 0,96; gasto total y gasto por categoría) la contribución
  individual de una variable puede tener un signo contraintuitivo («tus ingresos reducen tu
  ahorro»). Esa explicación solo está disponible en el endpoint técnico `/diagnostico`.
- **Controles automáticos** (`domain/guardrails.py`):
  - fidelidad numérica: cada cifra del texto debe estar en los HECHOS;
  - contenido prohibido: productos de inversión o crédito, garantías, juicios de valor y
    atributos personales;
  - estructura: mismas categorías y señales que las reglas, y longitud máxima.

  Si algún control falla, o la llamada al LLM falla, se muestra la plantilla determinista. El
  servicio nunca queda sin respuesta.
- **Modelo fijado** (`GEMINI_MODELO`, por defecto `gemini-3.5-flash-lite`), en lugar de un alias
  `latest`, para que los resultados sean reproducibles y trazables.
- **Salida JSON con esquema** (Pydantic), validada al recibirla.
- **Temperatura y semilla.** Por defecto se usa la temperatura del modelo, porque Google recomienda
  mantener el valor por defecto en la familia Gemini 3. Se envía una semilla fija, aunque no
  garantiza respuestas idénticas.
- **Reintentos.** Ante cuota agotada (429) y errores 5xx se reintenta con espera exponencial.
- **Registro** de cada llamada en `logs/llm_llamadas.jsonl`: modelo, tokens, latencia, controles y,
  opcionalmente, prompt y respuesta. La clave nunca se registra.
- **Health Score**: los pesos 40/30/30 y los rangos de la etiqueta proceden del diseño. Las escalas
  de cada factor son una propuesta provisional (ver `app/domain/health_score.py`). El buffer de
  liquidez se aproxima con el ahorro acumulado dividido por el gasto medio mensual, porque el
  dataset no contiene saldos.
- **Producción.** El mismo SDK (`google-genai`) permite usar Vertex AI con la cuenta de servicio
  del microservicio (`roles/aiplatform.user`).

## Datos y privacidad

El prototipo usa exclusivamente datos sintéticos. Según las condiciones del nivel gratuito de la
API de Gemini, Google puede usar el contenido enviado para mejorar sus productos. Por eso no deben
enviarse datos personales reales a través del nivel gratuito: una versión con usuarios reales
requeriría el nivel de pago o Vertex AI. Hay que comprobar las condiciones vigentes antes de
citarlas.
