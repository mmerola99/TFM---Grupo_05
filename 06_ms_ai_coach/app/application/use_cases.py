"""
Casos de uso del AI Coach.

Flujo de `asesoramiento` (pantalla Asesor IA):

  histórico del usuario ─► MotorAnalitico (modelos del registro + afilc_core)
        ─► DiagnosticoUsuario ─► Health Score, señales y oportunidades (reglas)
        ─► HECHOS ─► LLM (estrategia de prompt) ─► controles (guardrails)
        ─► texto del LLM si supera los controles; si no, plantilla.

Las decisiones (qué señales, qué oportunidades, qué importes) son siempre
de los modelos y de las reglas; el LLM no puede añadir ni quitar ninguna.
"""
import hashlib
import time
from typing import Dict, List, Optional, Tuple

from app.application.hechos import construir_hechos
from app.application.plantillas import narrativa_plantilla
from app.application.ports import HistorialRepository, LLMClient, MotorAnalitico, RegistroLlamadas
from app.application import prompts as P
from app.domain.entities import (Asesoramiento, DiagnosticoUsuario, HealthScore, LiquiditySignal,
                                 SavingOpportunity)
from app.domain.exceptions import ErrorLLM
from app.domain.guardrails import verificar_narrativa
from app.domain.health_score import calcular_health_score
from app.domain.senales import detectar_senales
from app.domain.formato import categoria

MAX_OPORTUNIDADES = 3
# Regla de visualización: no se muestran ajustes residuales de menos de 5 €
# (la capa prescriptiva puede asignar a la última categoría solo el resto
# de la brecha, p. ej. 0,35 €, que no aporta valor como tarjeta).
MIN_AHORRO_OPORTUNIDAD_EUR = 5.0


def _hash(texto: str) -> str:
    return hashlib.sha256(texto.encode('utf-8')).hexdigest()[:16]


class ServicioCoach:
    def __init__(self, repositorio: HistorialRepository, motor: MotorAnalitico,
                 llm: Optional[LLMClient] = None, registro: Optional[RegistroLlamadas] = None,
                 estrategia: str = 'few_shot', registrar_contenido: bool = True):
        if estrategia not in P.ESTRATEGIAS:
            raise ValueError(f"Estrategia desconocida: {estrategia}. Opciones: {P.ESTRATEGIAS}")
        self.repositorio = repositorio
        self.motor = motor
        self.llm = llm
        self.registro = registro
        self.estrategia = estrategia
        self.registrar_contenido = registrar_contenido
        self._cache_diag: Dict[int, DiagnosticoUsuario] = {}
        self._cache_aseso: Dict[Tuple[int, str], Asesoramiento] = {}

    # ------------------------------------------------------------------
    # Diagnóstico y Health Score
    # ------------------------------------------------------------------
    def diagnostico(self, user_id: int) -> DiagnosticoUsuario:
        if user_id not in self._cache_diag:
            hist = self.repositorio.historial(user_id)
            hist_obs = self.repositorio.historial_observado(user_id)
            self._cache_diag[user_id] = self.motor.diagnosticar(user_id, hist, hist_obs)
        return self._cache_diag[user_id]

    def health_score(self, user_id: int) -> HealthScore:
        d = self.diagnostico(user_id)
        return calcular_health_score(user_id, d.indicadores)

    # ------------------------------------------------------------------
    # Asesor IA: señales y oportunidades con texto
    # ------------------------------------------------------------------
    def asesoramiento(self, user_id: int, estrategia: Optional[str] = None,
                      usar_cache: bool = True) -> Asesoramiento:
        estrategia = estrategia or self.estrategia
        if estrategia not in P.ESTRATEGIAS:
            raise ValueError(f"Estrategia desconocida: {estrategia}. Opciones: {P.ESTRATEGIAS}")
        clave = (user_id, estrategia)
        if usar_cache and clave in self._cache_aseso:
            return self._cache_aseso[clave]

        d, hs, senales, oportunidades, hechos = self.preparar(user_id)
        narrativa, meta = self.narrar(hechos, estrategia, user_id)

        textos_op = {o['categoria']: o for o in narrativa['oportunidades']}
        for o in oportunidades:
            o.title = textos_op[o.category]['titulo']
            o.description = textos_op[o.category]['descripcion']
        textos_se = {s['tipo']: s for s in narrativa['senales']}
        for s in senales:
            s.message = textos_se[s.tipo]['mensaje']

        resultado = Asesoramiento(
            user_id=user_id, resumen=narrativa['resumen'], senales=senales, oportunidades=oportunidades,
            estado_vacio=not senales and not oportunidades, origen_texto=meta['origen_texto'],
            estrategia_prompt=estrategia if self.llm else None,
            modelo_llm=meta.get('modelo'), motivo_plantilla=meta.get('motivo_plantilla'),
            incidencias_control=meta.get('incidencias', []))
        if usar_cache:
            self._cache_aseso[clave] = resultado
        return resultado

    def preparar(self, user_id: int):
        """Parte determinista del asesoramiento: diagnóstico, Health Score,
        señales, oportunidades y HECHOS para el LLM. Pública para que los
        experimentos (07_experimentos_ia) comparen estrategias de prompt sobre
        exactamente los mismos HECHOS."""
        d = self.diagnostico(user_id)
        hs = calcular_health_score(user_id, d.indicadores)
        senales = detectar_senales(d)
        oportunidades = self._oportunidades_base(d)
        return d, hs, senales, oportunidades, construir_hechos(d, hs, senales, oportunidades)

    def _oportunidades_base(self, d: DiagnosticoUsuario) -> List[SavingOpportunity]:
        """Oportunidades = ajustes de la capa prescriptiva, priorizados por
        impacto (euros), con un máximo de 3 (diseño de la pantalla) y sin
        ajustes residuales."""
        ajustes = [a for a in d.plan_ajuste.ajustes if a.reduccion_sugerida_eur >= MIN_AHORRO_OPORTUNIDAD_EUR]
        ajustes = sorted(ajustes, key=lambda a: -a.reduccion_sugerida_eur)[:MAX_OPORTUNIDADES]
        return [SavingOpportunity(
            id=f"{d.user_id}-{d.mes_proyectado}-{a.categoria}", user_id=d.user_id, category=a.categoria,
            title=f"Puedes ahorrar en {categoria(a.categoria)}", description='',
            estimated_saving=a.reduccion_sugerida_eur) for a in ajustes]

    # ------------------------------------------------------------------
    # Redacción: LLM + controles, o plantilla
    # ------------------------------------------------------------------
    def narrar(self, hechos: Dict, estrategia: str, user_id: Optional[int] = None) -> Tuple[Dict, Dict]:
        """Devuelve (narrativa, metadatos). Público para que los
        experimentos puedan comparar estrategias con los mismos HECHOS."""
        cats = [o['categoria'] for o in hechos['oportunidades']]
        tipos = [s['tipo'] for s in hechos['senales']]
        if self.llm is None:
            return narrativa_plantilla(hechos), {'origen_texto': 'plantilla', 'motivo_plantilla': 'sin_llm'}

        meta = {'modelo': self.llm.modelo, 'llamadas': []}
        try:
            if estrategia == 'encadenado':
                analisis = self._llamar(P.SISTEMA_ANALISTA, P.prompt_analisis(hechos), P.AnalisisCoach,
                                        estrategia, 'analisis', user_id, meta)
                prompt = P.prompt_redaccion_encadenada(hechos, analisis)
            elif estrategia == 'few_shot':
                prompt = P.prompt_few_shot(hechos)
            else:
                prompt = P.prompt_zero_shot(hechos)
            narrativa = self._llamar(P.SISTEMA_REDACTOR, prompt, P.NarrativaCoach,
                                     estrategia, 'redaccion', user_id, meta)
        except ErrorLLM as e:
            self._registrar({'evento': 'resultado', 'user_id': user_id, 'estrategia': estrategia,
                             'origen_texto': 'plantilla', 'motivo': f'error_llm: {e}'})
            return narrativa_plantilla(hechos), {**meta, 'origen_texto': 'plantilla',
                                                 'motivo_plantilla': f'error_llm: {e}'}

        incidencias = verificar_narrativa(narrativa, hechos, cats, tipos)
        self._registrar({'evento': 'resultado', 'user_id': user_id, 'estrategia': estrategia,
                         'modelo': self.llm.modelo, 'controles_superados': not incidencias,
                         'incidencias': incidencias,
                         'origen_texto': 'plantilla' if incidencias else 'llm'})
        if incidencias:
            return narrativa_plantilla(hechos), {**meta, 'origen_texto': 'plantilla',
                                                 'motivo_plantilla': 'controles_no_superados',
                                                 'incidencias': incidencias, 'narrativa_llm': narrativa}
        return narrativa, {**meta, 'origen_texto': 'llm', 'incidencias': []}

    def _llamar(self, sistema, prompt, esquema, estrategia, paso, user_id, meta) -> Dict:
        t0 = time.perf_counter()
        evento = {'evento': 'llamada_llm', 'user_id': user_id, 'estrategia': estrategia, 'paso': paso,
                  'proveedor': self.llm.proveedor, 'modelo': self.llm.modelo,
                  'hash_prompt': _hash(sistema + prompt)}
        try:
            r = self.llm.generar_json(sistema, prompt, esquema)
        except ErrorLLM as e:
            evento.update({'ok': False, 'error': str(e),
                           'latencia_ms': round((time.perf_counter() - t0) * 1000, 1)})
            self._registrar(evento, sistema, prompt)
            raise
        evento.update({'ok': True, 'tokens_entrada': r.tokens_entrada, 'tokens_salida': r.tokens_salida,
                       'latencia_ms': r.latencia_ms})
        self._registrar(evento, sistema, prompt, r.texto_bruto)
        meta['llamadas'].append({k: evento[k] for k in ('paso', 'tokens_entrada', 'tokens_salida', 'latencia_ms')})
        return r.contenido

    def _registrar(self, evento, sistema=None, prompt=None, respuesta=None):
        if self.registro is None:
            return
        if self.registrar_contenido and prompt is not None:
            evento = {**evento, 'prompt_sistema': sistema, 'prompt_usuario': prompt, 'respuesta': respuesta}
        self.registro.registrar(evento)
