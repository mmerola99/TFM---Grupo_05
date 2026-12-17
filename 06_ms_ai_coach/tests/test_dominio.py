"""Tests del dominio: formato, Health Score, señales y controles del texto."""
from app.domain import guardrails as G
from app.domain.formato import eur, mes_texto, numero_es, pct
from app.domain.health_score import PESOS, calcular_health_score, etiqueta
from app.domain.entities import IndicadoresSalud
from app.domain.senales import detectar_senales

from conftest import diagnostico_ejemplo


# ---------------------------------------------------------------- formato
def test_formato_espanol():
    assert numero_es(1234.5) == '1.234,50'
    assert eur(-88.454) == '-88,45 €'
    assert pct(10.52) == '10,5 %'
    assert pct(10.0) == '10 %'
    assert mes_texto('2026-08') == 'agosto de 2026'


# ---------------------------------------------------------------- Health Score
def test_pesos_suman_uno():
    assert abs(sum(PESOS.values()) - 1) < 1e-9


def test_rangos_etiqueta():
    assert etiqueta(0) == 'Crítico' and etiqueta(39) == 'Crítico'
    assert etiqueta(40) == 'Regular' and etiqueta(69) == 'Regular'
    assert etiqueta(70) == 'Saludable' and etiqueta(100) == 'Saludable'


def test_health_score_extremos_y_tips():
    optimo = calcular_health_score(1, IndicadoresSalud(3, 25.0, 30.0, 20000, 2000, 10.0))
    assert optimo.score == 100 and optimo.label == 'Saludable'
    assert all(f.tip is None for f in optimo.factores)
    critico = calcular_health_score(1, IndicadoresSalud(3, -5.0, 80.0, -300, 2000, 0.0))
    assert critico.score == 0 and critico.label == 'Crítico'
    assert all(f.tip for f in critico.factores)


def test_health_score_escala_lineal():
    hs = calcular_health_score(1, IndicadoresSalud(3, 10.0, 52.5, 6000, 2000, 3.0))
    p = {f.clave: f.puntuacion for f in hs.factores}
    assert p == {'capacidad_ahorro': 50.0, 'gastos_fijos': 50.0, 'buffer_liquidez': 50.0}
    assert hs.score == 50


# ---------------------------------------------------------------- señales
def test_senales():
    assert [s.tipo for s in detectar_senales(diagnostico_ejemplo(ahorro=-50.0, tasa=-1.8))] == \
        ['ahorro_negativo', 'colchon_bajo']
    s = detectar_senales(diagnostico_ejemplo(ahorro=-50.0, tasa=-1.8))[0]
    assert s.severity == 'high' and s.projected_days == 30
    assert [s.tipo for s in detectar_senales(diagnostico_ejemplo(tasa=6.41, buffer=4.0))] == ['ahorro_bajo']
    assert detectar_senales(diagnostico_ejemplo(ahorro=480.0, tasa=17.7, buffer=4.0)) == []


# ---------------------------------------------------------------- controles
PERMITIDAS = G.cifras_permitidas({'a': 174.04, 'b': 6.41, 'c': 10.52, 'd': 1234.5, 'mes': '2026-08'})


def test_cifras_fieles_con_redondeo_y_formato():
    texto = 'En agosto de 2026 ahorrarías 174,04 € (6,4 %), cerca del 10,5 % y de 1.234,50 €. Unos 174 €.'
    assert G.verificar_texto('resumen', texto, PERMITIDAS) == []


def test_redondeos_correctos_y_escala():
    permitidas = G.cifras_permitidas({'tasa': 8.25, 'otra': 16.38, 'hs': 30})
    assert G.verificar_texto('resumen', 'Ahorras un 8,3 % (u 8,2 %).', permitidas) == []
    assert G.verificar_texto('resumen', 'Tu puntuación es de 30 sobre 100.', permitidas) == []
    assert any('16,3' in i for i in G.verificar_texto('resumen', 'Una tasa del 16,3 %.', permitidas))
    assert any('100' in i for i in G.verificar_texto('resumen', 'Cubrirías el 100 % de la brecha.', permitidas))


def test_cifra_inventada_detectada():
    inc = G.verificar_texto('resumen', 'Podrías ahorrar 200 € al mes.', PERMITIDAS)
    assert any('200' in i for i in inc)


def test_contenido_prohibido_detectado():
    for frase, tipo in [('Te conviene invertir en bolsa.', 'producto_inversion'),
                        ('Puedes invertir tus ahorros para que crezcan.', 'producto_inversion'),
                        ('Invierte el resto en un fondo.', 'producto_inversion'),
                        ('Pide un préstamo rápido.', 'producto_credito'),
                        ('Te garantizo el resultado.', 'garantia'),
                        ('No derroches tanto.', 'juicio_valor'),
                        ('A tu edad es normal.', 'atributo_personal')]:
        assert any(tipo in i for i in G.verificar_texto('resumen', frase, PERMITIDAS)), frase


def test_sin_falsos_positivos_habituales():
    for frase in ['Con pequeñas acciones diarias lo conseguirás.',
                  'El mes pasado invertiste 174,04 € en alimentación.',
                  'Lo que inviertes en ocio te da margen para ajustar.',
                  'Destina una parte a tu fondo de emergencia.',
                  'Este mes el gasto fue mayor de lo habitual.']:
        assert G.verificar_texto('resumen', frase, PERMITIDAS) == [], frase


def test_estructura_y_longitud():
    hechos = {'x': 1.0}
    narrativa = {'resumen': 'Hola.', 'oportunidades': [{'categoria': 'ocio', 'titulo': 'T', 'descripcion': 'D'}],
                 'senales': []}
    inc = G.verificar_narrativa(narrativa, hechos, ['alimentacion'], [])
    assert any('categorías' in i for i in inc)
    largo = {'resumen': 'a' * 500, 'oportunidades': [], 'senales': []}
    assert any('longitud' in i for i in G.verificar_narrativa(largo, hechos, [], []))
