"""
Adaptador de datos del prototipo: lee el histórico usuario-mes del CSV
generado por el pipeline (data/clean/dataset_final_usuarios_tink.csv).

En la arquitectura final este puerto se implementaría leyendo las
transacciones de ms-finance (o la tabla analítica agregada por mes); el
resto del servicio no cambia, porque solo depende del puerto
HistorialRepository.
"""
import os
from typing import Optional

import pandas as pd

from app.domain.exceptions import UsuarioNoEncontrado

COLUMNAS_OBSERVADO = ['user_id', 'gasto_total', 'vivienda', 'alimentacion', 'transporte', 'ocio', 'otros']


class CsvHistorialRepository:
    def __init__(self, ruta_dataset: str, ruta_observado: Optional[str] = None):
        if not os.path.exists(ruta_dataset):
            raise FileNotFoundError(
                f"No se encuentra el dataset {ruta_dataset}. Genera el dataset con el pipeline "
                "(01_pipeline_tink) o indica otra ruta en la variable AFILC_DATASET.")
        self._df = pd.read_csv(ruta_dataset)
        self._grupos = self._df.groupby('user_id').indices          # user_id -> posiciones
        self._obs = None
        if ruta_observado and os.path.exists(ruta_observado):
            obs = pd.read_csv(ruta_observado, usecols=COLUMNAS_OBSERVADO)
            self._obs, self._grupos_obs = obs, obs.groupby('user_id').indices

    @property
    def n_usuarios(self) -> int:
        return len(self._grupos)

    def usuarios(self):
        return sorted(int(u) for u in self._grupos)

    def historial(self, user_id: int) -> pd.DataFrame:
        pos = self._grupos.get(user_id)
        if pos is None:
            raise UsuarioNoEncontrado(f"Usuario {user_id} no encontrado")
        return self._df.iloc[pos].copy()

    def historial_observado(self, user_id: int) -> Optional[pd.DataFrame]:
        if self._obs is None:
            return None
        pos = self._grupos_obs.get(user_id)
        return None if pos is None else self._obs.iloc[pos].copy()
