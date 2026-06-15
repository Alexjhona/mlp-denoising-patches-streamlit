"""Utilidades compartidas para generar ruido gaussiano reproducible."""

from __future__ import annotations

import numpy as np


SEMILLA_RUIDO = 42


def agregar_ruido(
    imagen: np.ndarray, nivel: float, semilla: int = SEMILLA_RUIDO
) -> np.ndarray:
    """Suma ruido gaussiano a una imagen normalizada y conserva el rango [0, 1]."""
    imagen_float = np.asarray(imagen, dtype=np.float32)
    generador = np.random.default_rng(semilla)
    ruido = generador.standard_normal(imagen_float.shape, dtype=np.float32)
    return np.clip(
        imagen_float + ruido * np.float32(nivel),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)
