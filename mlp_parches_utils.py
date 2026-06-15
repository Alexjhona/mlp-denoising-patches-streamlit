"""Extraccion y reconstruccion de imagenes RGB mediante parches superpuestos."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from tensorflow import keras


TAMANO_PARCHE = 8
STRIDE = 4
CANALES = 3
DIMENSION_PARCHE = TAMANO_PARCHE * TAMANO_PARCHE * CANALES


@dataclass(frozen=True)
class ResultadoParches:
    imagen: np.ndarray
    cantidad_parches: int
    segundos: float


def _dimension_rellena(dimension: int, tamano: int, stride: int) -> int:
    if dimension <= tamano:
        return tamano
    pasos = math.ceil((dimension - tamano) / stride)
    return pasos * stride + tamano


def extraer_parches(
    imagen: np.ndarray,
    tamano: int = TAMANO_PARCHE,
    stride: int = STRIDE,
) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]:
    """Extrae parches RGB y rellena solo los bordes necesarios."""
    imagen = np.asarray(imagen, dtype=np.float32)
    if imagen.ndim != 3 or imagen.shape[2] != CANALES:
        raise ValueError("La imagen debe tener forma (alto, ancho, 3).")

    alto, ancho = imagen.shape[:2]
    alto_relleno = _dimension_rellena(alto, tamano, stride)
    ancho_relleno = _dimension_rellena(ancho, tamano, stride)
    relleno = (
        (0, alto_relleno - alto),
        (0, ancho_relleno - ancho),
        (0, 0),
    )
    imagen_rellena = np.pad(imagen, relleno, mode="edge")

    posiciones: list[tuple[int, int]] = []
    parches = []
    for fila in range(0, alto_relleno - tamano + 1, stride):
        for columna in range(0, ancho_relleno - tamano + 1, stride):
            parche = imagen_rellena[
                fila : fila + tamano,
                columna : columna + tamano,
            ]
            parches.append(parche.reshape(-1))
            posiciones.append((fila, columna))

    return (
        np.asarray(parches, dtype=np.float32),
        posiciones,
        (alto_relleno, ancho_relleno),
    )


def reconstruir_desde_parches(
    parches: np.ndarray,
    posiciones: list[tuple[int, int]],
    forma_rellena: tuple[int, int],
    forma_original: tuple[int, int],
    tamano: int = TAMANO_PARCHE,
) -> np.ndarray:
    """Promedia las zonas superpuestas y elimina el relleno."""
    alto_relleno, ancho_relleno = forma_rellena
    suma = np.zeros((alto_relleno, ancho_relleno, CANALES), dtype=np.float32)
    pesos = np.zeros((alto_relleno, ancho_relleno, 1), dtype=np.float32)

    for parche_vector, (fila, columna) in zip(parches, posiciones):
        parche = parche_vector.reshape(tamano, tamano, CANALES)
        suma[fila : fila + tamano, columna : columna + tamano] += parche
        pesos[fila : fila + tamano, columna : columna + tamano] += 1.0

    reconstruida = suma / np.maximum(pesos, 1.0)
    alto, ancho = forma_original
    return np.clip(reconstruida[:alto, :ancho], 0.0, 1.0)


def restaurar_imagen_por_parches(
    modelo: keras.Model,
    imagen: np.ndarray,
    batch_size: int = 1024,
    tamano: int = TAMANO_PARCHE,
    stride: int = STRIDE,
) -> ResultadoParches:
    """Restaura una imagen sin cambiar sus dimensiones."""
    inicio = time.perf_counter()
    imagen = np.asarray(imagen, dtype=np.float32)
    forma_original = imagen.shape[:2]
    parches, posiciones, forma_rellena = extraer_parches(
        imagen,
        tamano=tamano,
        stride=stride,
    )
    restaurados = modelo.predict(parches, batch_size=batch_size, verbose=0)
    salida = reconstruir_desde_parches(
        restaurados,
        posiciones,
        forma_rellena,
        forma_original,
        tamano=tamano,
    )
    return ResultadoParches(
        imagen=salida,
        cantidad_parches=len(parches),
        segundos=time.perf_counter() - inicio,
    )
