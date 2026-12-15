"""Constantes compartidas. [v2-evolucion] Antes definidas en 04_modelos_predictivos/."""
RANDOM_STATE = 42

# Categorías de gasto del dataset usuario-mes
CATEGORIAS = ['vivienda', 'alimentacion', 'transporte', 'ocio',
              'salud', 'educacion', 'otros']

# Perfil laboral (categórica nominal) y columnas dummy resultantes
# (junior = categoría base, omitida con drop_first=True)
PERFIL_CATEGORIAS = ['junior', 'medio', 'senior', 'freelance']
PERFIL_ONEHOT_COLS = ['perfil_medio', 'perfil_senior', 'perfil_freelance']

# Umbral por defecto del perfil de ahorro si no existe el JSON de umbrales
UMBRAL_AHORRO_FALLBACK = 15.0
