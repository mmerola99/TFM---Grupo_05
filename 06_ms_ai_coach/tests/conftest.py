"""Objetos de prueba: diagnósticos sintéticos y dobles de los puertos, para
probar el dominio, los casos de uso y la API sin datos ni modelos."""
import copy

import pytest

from app.domain.entities import (AjusteGasto, DiagnosticoUsuario, FactorExplicativo, IndicadoresSalud,
                                 PlanAjuste, Segmento)
from app.domain.exceptions import DatosInsuficientes, UsuarioNoEncontrado


def diagnostico_ejemplo(user_id=7, ahorro=174.04, tasa=6.41, ajustes=None, buffer=0.51,
                        requiere_ajuste=True):
    if ajustes is None:
        ajustes = [AjusteGasto('alimentacion', 657.11, 65.71, 10.0),
                   AjusteGasto('transporte', 236.86, 23.69, 10.0),
                   AjusteGasto('otros', 355.31, 22.17, 6.2)]
    return DiagnosticoUsuario(
        user_id=user_id, ultimo_mes_real='2026-07', mes_proyectado='2026-08', meses_observados=16,
        salario_ultimo_mes_eur=2714.65, ahorro_ultimo_mes_eur=367.58,
        gasto_ultimo_mes_eur={'vivienda': 946.73, 'alimentacion': 657.11, 'transporte': 236.86, 'ocio': 151.06,
                              'salud': 0.0, 'educacion': 0.0, 'otros': 355.31},
        ahorro_proyectado_eur=ahorro, tasa_ahorro_proyectada_pct=tasa, umbral_ahorro_pct=10.52,
        perfil_ahorro_proyectado='ahorro_insuficiente' if requiere_ajuste else 'ahorro_adecuado',
        prob_ahorro_insuficiente=0.64,
        factores_explicativos=[FactorExplicativo('ahorro_lag2', 'ahorro de hace dos meses', -56.78),
                               FactorExplicativo('edad', 'edad', 12.0),
                               FactorExplicativo('ocio_lag1', 'gasto en ocio del mes anterior', -20.1)],
        plan_ajuste=PlanAjuste(requiere_ajuste=requiere_ajuste, objetivo_pct=10.52,
                               brecha_ahorro_eur=111.57 if requiere_ajuste else 0.0,
                               brecha_cubierta_pct=100.0 if requiere_ajuste else 0.0,
                               tasa_ahorro_tras_ajuste_pct=10.52 if requiere_ajuste else None,
                               ajustes=ajustes if requiere_ajuste else []),
        segmento=Segmento(4, 'S4', 6.1, 19157),
        indicadores=IndicadoresSalud(3, 6.54, 36.23, 1400.0, 2740.0, buffer))


class RepoFalso:
    n_usuarios = 3

    def usuarios(self):
        return [7, 8, 9]

    def historial(self, user_id):
        if user_id not in (7, 8, 9):
            raise UsuarioNoEncontrado(f'Usuario {user_id} no encontrado')
        return user_id

    def historial_observado(self, user_id):
        return None


class MotorFalso:
    versiones = {'modelo1_ahorro': 'test'}

    def __init__(self, diagnosticos=None):
        self.diagnosticos = diagnosticos or {
            7: diagnostico_ejemplo(7),
            8: diagnostico_ejemplo(8, ahorro=480.0, tasa=17.68, requiere_ajuste=False, buffer=7.5),
        }

    def diagnosticar(self, user_id, historial, historial_observado=None):
        if user_id not in self.diagnosticos:
            raise DatosInsuficientes(f'El usuario {user_id} no tiene al menos 3 meses de histórico')
        return copy.deepcopy(self.diagnosticos[user_id])


class RegistroMemoria:
    def __init__(self):
        self.eventos = []

    def registrar(self, evento):
        self.eventos.append(evento)


@pytest.fixture
def registro():
    return RegistroMemoria()
