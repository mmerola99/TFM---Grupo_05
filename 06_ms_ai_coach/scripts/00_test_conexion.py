"""
Prueba de conexión con la API de Gemini (no usa los datos del TFM).

Uso, desde la carpeta 06_ms_ai_coach:
    python scripts/00_test_conexion.py

Comprueba, por orden:
 1. que la variable GEMINI_API_KEY está definida (en el entorno o en .env);
 2. que el modelo configurado (GEMINI_MODELO) está disponible para la clave;
 3. que una llamada mínima con salida JSON estructurada funciona.

La clave nunca se imprime.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel  # noqa: E402

from app.core.config import cargar_configuracion  # noqa: E402


class Saludo(BaseModel):
    saludo: str
    idioma: str


def main():
    cfg = cargar_configuracion()
    print('=' * 60)
    print('PRUEBA DE CONEXIÓN CON GEMINI')
    print('=' * 60)

    clave = cfg.gemini_api_key
    if not clave:
        print('[ERROR] No se encuentra GEMINI_API_KEY.')
        print('        Crea el archivo 06_ms_ai_coach/.env a partir de .env.example y escribe tu clave.')
        sys.exit(1)
    print('[OK] Clave GEMINI_API_KEY encontrada (no se muestra).')

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print('[ERROR] Falta el paquete google-genai: pip install -r requirements.txt')
        sys.exit(1)

    cliente = genai.Client(api_key=clave)

    # 2. Modelos disponibles
    print(f'\nModelo configurado (GEMINI_MODELO): {cfg.gemini_modelo}')
    try:
        nombres = sorted(m.name.replace('models/', '') for m in cliente.models.list())
    except Exception as e:
        print(f'[ERROR] No se pudo consultar la lista de modelos: {str(e)[:300]}')
        print('        Revisa que la clave sea correcta y que no haya sido revocada.')
        sys.exit(1)
    texto = [n for n in nombres if n.startswith('gemini') and not any(
        x in n for x in ('image', 'tts', 'audio', 'live', 'embedding', 'transcribe'))]
    print('Modelos de texto Gemini disponibles para tu clave:')
    for n in texto:
        print(f"   {'->' if n == cfg.gemini_modelo else '  '} {n}")
    if cfg.gemini_modelo not in nombres:
        print(f'[ERROR] El modelo {cfg.gemini_modelo} no está disponible. Elige uno de la lista y '
              'escríbelo en GEMINI_MODELO dentro de .env.')
        sys.exit(1)
    print(f'[OK] {cfg.gemini_modelo} disponible.')

    # 3. Llamada mínima con salida JSON
    print('\nLlamada de prueba con salida JSON estructurada...')
    t0 = time.perf_counter()
    try:
        resp = cliente.models.generate_content(
            model=cfg.gemini_modelo,
            contents='Devuelve un saludo breve para el usuario de una app de finanzas personales.',
            config=types.GenerateContentConfig(response_mime_type='application/json', response_schema=Saludo))
    except Exception as e:
        codigo = getattr(e, 'code', None)
        print(f'[ERROR] La llamada ha fallado (código {codigo}): {str(e)[:300]}')
        if codigo == 429:
            print('        Cuota agotada: espera un minuto (límite por minuto) o hasta mañana (límite diario).')
        sys.exit(1)
    latencia = (time.perf_counter() - t0) * 1000
    print(f'[OK] Respuesta: {resp.text}')
    uso = resp.usage_metadata
    print(f'     Modelo: {resp.model_version} | tokens entrada {uso.prompt_token_count}, '
          f'salida {uso.candidates_token_count} | {latencia:.0f} ms')
    print('\nConexión correcta. Ya puedes usar COACH_LLM=gemini.')


if __name__ == '__main__':
    main()
