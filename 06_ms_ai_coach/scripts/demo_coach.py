"""
Demostración del AI Coach por línea de comandos (sin arrancar la API).

Uso, desde la carpeta 06_ms_ai_coach:
    python scripts/demo_coach.py                         # LLM simulado, primer usuario con proyección
    python scripts/demo_coach.py --user-id 2 --llm gemini
    python scripts/demo_coach.py --user-id 2 --llm gemini --todas   # compara las 3 estrategias
    python scripts/demo_coach.py --llm mock:infiel       # comprueba que actúan los controles
"""
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore', category=UserWarning)

from app.application.prompts import ESTRATEGIAS  # noqa: E402
from app.core.contenedor import crear_servicio  # noqa: E402
from app.domain.exceptions import DatosInsuficientes  # noqa: E402
from app.domain.formato import eur, pct  # noqa: E402


def primer_usuario_con_proyeccion(servicio):
    for uid in servicio.repositorio.usuarios():
        try:
            servicio.diagnostico(uid)
            return uid
        except DatosInsuficientes:
            continue
    raise SystemExit('Ningún usuario tiene histórico suficiente.')


def mostrar(a):
    print(f"\n  Resumen: {a.resumen}")
    for s in a.senales:
        print(f"  [Señal {s.severity}] {s.message}")
    for o in a.oportunidades:
        print(f"  [Oportunidad] {o.title} — {o.description} (≈ {eur(o.estimated_saving)})")
    if a.estado_vacio:
        print('  (estado vacío: sin señales ni oportunidades)')
    print(f"  Origen del texto: {a.origen_texto}"
          + (f" | motivo: {a.motivo_plantilla}" if a.motivo_plantilla else ''))
    for i in a.incidencias_control:
        print(f"    - control: {i}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--user-id', type=int)
    ap.add_argument('--llm', default=None, help='mock | mock:infiel | gemini | ninguno (por defecto, COACH_LLM)')
    ap.add_argument('--estrategia', default=None, choices=ESTRATEGIAS)
    ap.add_argument('--todas', action='store_true', help='ejecuta las 3 estrategias de prompt')
    args = ap.parse_args()

    print('Cargando datos y modelos...')
    servicio = crear_servicio(proveedor_llm=args.llm, estrategia=args.estrategia)
    uid = args.user_id or primer_usuario_con_proyeccion(servicio)

    d = servicio.diagnostico(uid)
    hs = servicio.health_score(uid)
    print('=' * 70)
    print(f"USUARIO {uid} — último mes real {d.ultimo_mes_real}, proyección {d.mes_proyectado}")
    print('=' * 70)
    print(f"  Ahorro previsto (Modelo 1-bis): {eur(d.ahorro_proyectado_eur)} "
          f"({pct(d.tasa_ahorro_proyectada_pct)}; objetivo {pct(d.umbral_ahorro_pct)}) -> {d.perfil_ahorro_proyectado}")
    if d.prob_ahorro_insuficiente is not None:
        print(f"  Prob. ahorro insuficiente (Modelo 2): {d.prob_ahorro_insuficiente:.2f}")
    if d.segmento:
        print(f"  Segmento: {d.segmento.etiqueta}")
    print(f"  Health Score: {hs.score} ({hs.label}) — "
          + ', '.join(f"{f.nombre} {f.puntuacion:.0f}" for f in hs.factores))
    print('  Explicación local del Modelo 1-bis (uso técnico; no se comunica al usuario por la colinealidad '
          'entre variables):\n    ' + ', '.join(f"{f.variable} ({f.contribucion_eur:+.0f} €)"
                                     for f in d.factores_explicativos[:3]))

    llm = servicio.llm
    print(f"\nLLM: {'ninguno (plantillas)' if llm is None else f'{llm.proveedor} / {llm.modelo}'}")
    estrategias = ESTRATEGIAS if args.todas else [args.estrategia or servicio.estrategia]
    for e in estrategias:
        print('-' * 70)
        print(f"Estrategia: {e}")
        mostrar(servicio.asesoramiento(uid, estrategia=e, usar_cache=False))
    print('-' * 70)
    print(f"Registro de llamadas: {getattr(servicio.registro, 'ruta', '-')}")


if __name__ == '__main__':
    main()
