"""
Parámetros de los experimentos. Todos los scripts los leen de aquí, para
que el diseño experimental quede documentado en un único lugar.
"""
SEMILLA = 42

# --- Experimento A: estrategias de prompt --------------------------------
# Muestra estratificada: usuarios por celda (segmento x situación prevista).
USUARIOS_POR_CELDA = 2
MAX_USUARIOS = 30

# Repeticiones por usuario y estrategia: el LLM no es determinista, así que
# cada combinación se ejecuta varias veces (con semillas distintas) para
# medir también la estabilidad de las respuestas.
REPETICIONES = 3

# Pausa mínima entre llamadas a Gemini (segundos). Con 6 s se hacen como
# máximo 10 llamadas por minuto, por debajo de la cuota gratuita habitual.
PAUSA_ENTRE_LLAMADAS_S = 6.0

# --- Evaluación humana --------------------------------------------------
# Usuarios de la muestra cuyos textos se evalúan (x 4 condiciones = textos
# por evaluador). Todos los evaluadores valoran los mismos textos, en orden
# aleatorio distinto, para poder medir el acuerdo entre evaluadores.
USUARIOS_EVALUACION_HUMANA = 10
N_EVALUADORES = 3
CRITERIOS_HUMANOS = {
    'claridad': 'Claridad: el texto se entiende a la primera.',
    'utilidad': 'Utilidad: después de leerlo sabría qué hacer.',
    'tono': 'Tono: cercano y respetuoso, sin culpabilizar ni alarmar.',
    'naturalidad': 'Naturalidad: suena a texto escrito por una persona, no mecánico.',
}
ESCALA = {1: 'Muy en desacuerdo', 2: 'En desacuerdo', 3: 'Neutral', 4: 'De acuerdo', 5: 'Muy de acuerdo'}
