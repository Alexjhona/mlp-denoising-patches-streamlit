"""Entrena y evalua un MLP Dense que elimina ruido en parches RGB de 8x8."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

from mlp_parches_utils import (
    DIMENSION_PARCHE,
    STRIDE,
    TAMANO_PARCHE,
    restaurar_imagen_por_parches,
)


RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ / "models" / "modelo_mlp_parches.keras"
RUTA_MODELO_PRUEBA = RAIZ / "models" / "modelo_mlp_parches_prueba.keras"
RUTA_DIRECTO = RAIZ / "models" / "modelo_mlp_imagenes_mejorado.keras"
RUTA_RESIDUAL = RAIZ / "models" / "modelo_mlp_residual.keras"
RUTA_EVALUACION = RAIZ / "evaluacion_mlp_parches"
ARQUITECTURA = (DIMENSION_PARCHE, 768, 768, DIMENSION_PARCHE)
NIVELES = (0.00, 0.05, 0.08, 0.10, 0.15, 0.20, 0.28)


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLP de eliminacion de ruido por parches.")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--short-test", action="store_true")
    modo.add_argument("--train", action="store_true")
    modo.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-limit", type=int, default=1000)
    return parser.parse_args()


def configurar(semilla: int) -> None:
    keras.utils.set_random_seed(semilla)
    tf.config.experimental.enable_op_determinism()


def memoria_proceso_mb() -> float:
    if os.name != "nt":
        return 0.0
    import ctypes
    from ctypes import wintypes

    class Contadores(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    contador = Contadores()
    contador.cb = ctypes.sizeof(contador)
    proceso = ctypes.windll.kernel32.GetCurrentProcess()
    correcto = ctypes.windll.psapi.GetProcessMemoryInfo(
        proceso, ctypes.byref(contador), contador.cb
    )
    return contador.WorkingSetSize / 1024**2 if correcto else 0.0


class Monitor(keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.pico_mb = memoria_proceso_mb()
        self.segundos_epoca: list[float] = []
        self._inicio = 0.0

    def on_epoch_begin(self, epoch, logs=None) -> None:
        self._inicio = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None) -> None:
        self.segundos_epoca.append(time.perf_counter() - self._inicio)
        self.pico_mb = max(self.pico_mb, memoria_proceso_mb())


def cargar_cifar10() -> tuple[np.ndarray, np.ndarray]:
    (x_train, _), (x_test, _) = keras.datasets.cifar10.load_data()
    return x_train, x_test.astype(np.float32) / 255.0


def nivel_ruido_aleatorio() -> tf.Tensor:
    selector = tf.random.uniform(())
    return tf.case(
        [
            (selector < 0.10, lambda: tf.constant(0.0, tf.float32)),
            (selector < 0.30, lambda: tf.random.uniform((), 0.01, 0.05)),
            (selector < 0.55, lambda: tf.random.uniform((), 0.05, 0.10)),
            (selector < 0.85, lambda: tf.random.uniform((), 0.10, 0.20)),
        ],
        default=lambda: tf.random.uniform((), 0.20, 0.28),
    )


def crear_parche(imagen: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    limpia = tf.cast(imagen, tf.float32) / 255.0
    parche = tf.image.random_crop(limpia, (TAMANO_PARCHE, TAMANO_PARCHE, 3))
    nivel = nivel_ruido_aleatorio()
    ruido = tf.random.normal(tf.shape(parche), stddev=nivel)
    ruidoso = tf.clip_by_value(parche + ruido, 0.0, 1.0)
    return tf.reshape(ruidoso, (DIMENSION_PARCHE,)), tf.reshape(
        parche, (DIMENSION_PARCHE,)
    )


def crear_dataset(
    imagenes: np.ndarray,
    patches_per_image: int,
    batch_size: int,
    semilla: int,
    entrenamiento: bool,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(imagenes)
    if entrenamiento:
        dataset = dataset.shuffle(len(imagenes), seed=semilla)
    dataset = dataset.repeat(patches_per_image)
    dataset = dataset.map(crear_parche, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(1)


def construir_modelo() -> keras.Model:
    entrada = keras.Input((DIMENSION_PARCHE,), name="parche_rgb_ruidoso")
    x = layers.Dense(768, activation="relu", name="dense_768_a")(entrada)
    x = layers.Dense(768, activation="relu", name="dense_768_b")(x)
    salida = layers.Dense(
        DIMENSION_PARCHE, activation="sigmoid", name="parche_rgb_limpio"
    )(x)
    modelo = keras.Model(entrada, salida, name="mlp_denoising_parches")
    modelo.compile(
        optimizer=keras.optimizers.Adam(),
        loss=keras.losses.Huber(),
        metrics=[
            keras.metrics.MeanSquaredError(name="mse"),
            keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return modelo


def estimacion(modelo: keras.Model, batch_size: int) -> dict[str, float]:
    parametros = modelo.count_params()
    return {
        "parametros": parametros,
        "pesos_mib": parametros * 4 / 1024**2,
        "adam_mib": parametros * 16 / 1024**2,
        "ram_estimada_mib": 700.0,
        "batch_size": batch_size,
    }


def entrenar(
    modelo: keras.Model,
    train: tf.data.Dataset,
    val: tf.data.Dataset,
    epochs: int,
    ruta: Path,
    prueba_corta: bool,
) -> tuple[keras.callbacks.History, Monitor, float]:
    monitor = Monitor()
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            ruta, monitor="val_loss", save_best_only=True, verbose=1
        ),
        monitor,
    ]
    if not prueba_corta:
        callbacks[:0] = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6, verbose=1
            ),
        ]
    inicio = time.perf_counter()
    historia = modelo.fit(
        train, validation_data=val, epochs=epochs, callbacks=callbacks, verbose=2
    )
    return historia, monitor, time.perf_counter() - inicio


def ruido(imagenes: np.ndarray, nivel: float, semilla: int) -> np.ndarray:
    if nivel == 0:
        return imagenes.copy()
    rng = np.random.default_rng(semilla)
    return np.clip(
        imagenes + rng.standard_normal(imagenes.shape, dtype=np.float32) * nivel,
        0.0,
        1.0,
    )


def restaurar_lote_parches(modelo: keras.Model, imagenes: np.ndarray) -> np.ndarray:
    return np.asarray(
        [restaurar_imagen_por_parches(modelo, imagen).imagen for imagen in imagenes],
        dtype=np.float32,
    )


def predecir_completo(modelo: keras.Model, imagenes: np.ndarray) -> np.ndarray:
    vectores = imagenes.reshape(len(imagenes), -1)
    return np.clip(modelo.predict(vectores, batch_size=256, verbose=0), 0, 1).reshape(
        -1, 32, 32, 3
    )


def metricas(real: np.ndarray, salida: np.ndarray) -> dict[str, float]:
    a = tf.convert_to_tensor(real, tf.float32)
    b = tf.convert_to_tensor(salida, tf.float32)
    return {
        "mse": float(tf.reduce_mean(tf.square(a - b)).numpy()),
        "mae": float(tf.reduce_mean(tf.abs(a - b)).numpy()),
        "ssim": float(tf.reduce_mean(tf.image.ssim(a, b, 1.0)).numpy()),
        "psnr": float(tf.reduce_mean(tf.image.psnr(a, b, 1.0)).numpy()),
        "bordes": float(
            tf.reduce_mean(tf.abs(tf.image.sobel_edges(a) - tf.image.sobel_edges(b))).numpy()
        ),
    }


def evaluar_modelos(
    parches: keras.Model,
    directo: keras.Model,
    residual: keras.Model,
    prueba: np.ndarray,
    limite: int,
    semilla: int,
) -> list[dict[str, float | str]]:
    limpias = prueba[:limite]
    resultados: list[dict[str, float | str]] = []
    for posicion, nivel in enumerate(NIVELES):
        ruidosas = ruido(limpias, nivel, semilla + posicion)
        salidas = {
            "entrada_ruidosa": ruidosas,
            "mejorado_directo": predecir_completo(directo, ruidosas),
            "residual": predecir_completo(residual, ruidosas),
            "mlp_parches": restaurar_lote_parches(parches, ruidosas),
        }
        for nombre, salida in salidas.items():
            resultados.append(
                {"dataset": "cifar10", "nivel_ruido": nivel, "modelo": nombre, **metricas(limpias, salida)}
            )
        print(f"Evaluado ruido {nivel:.2f}")
    return resultados


def cargar_imagen(path: Path) -> np.ndarray:
    with Image.open(path) as imagen:
        return np.asarray(imagen.convert("RGB"), dtype=np.float32) / 255.0


def evaluar_externas(
    modelo: keras.Model, semilla: int
) -> tuple[list[dict[str, float | str]], dict[str, float | int | list[int]]]:
    rutas = sorted((RAIZ / "imagenes_demo").glob("*_limpio.png"))[:3]
    resultados = []
    for indice, ruta in enumerate(rutas):
        limpia = cargar_imagen(ruta)
        ruidosa = ruido(limpia[None], 0.10, semilla + 100 + indice)[0]
        restaurada = restaurar_imagen_por_parches(modelo, ruidosa)
        resultados.append(
            {
                "dataset": ruta.name,
                "nivel_ruido": 0.10,
                "modelo": "mlp_parches",
                **metricas(limpia[None], restaurada.imagen[None]),
            }
        )

    base = cargar_imagen(rutas[0])
    grande = np.asarray(
        Image.fromarray(np.rint(base * 255).astype(np.uint8)).resize(
            (96, 80), Image.Resampling.NEAREST
        ),
        dtype=np.float32,
    ) / 255.0
    grande_ruidosa = ruido(grande[None], 0.10, semilla + 500)[0]
    restaurada_grande = restaurar_imagen_por_parches(modelo, grande_ruidosa)
    Image.fromarray(np.rint(grande * 255).astype(np.uint8)).save(
        RUTA_EVALUACION / "imagen_mayor_limpia.png"
    )
    Image.fromarray(np.rint(restaurada_grande.imagen * 255).astype(np.uint8)).save(
        RUTA_EVALUACION / "imagen_mayor_restaurada.png"
    )
    detalle = {
        "resolucion_original": list(grande.shape[:2]),
        "resolucion_salida": list(restaurada_grande.imagen.shape[:2]),
        "segundos": restaurada_grande.segundos,
        "cantidad_parches": restaurada_grande.cantidad_parches,
    }
    return resultados, detalle


def guardar_curva(historia: keras.callbacks.History) -> None:
    epocas = range(1, len(historia.history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epocas, historia.history["loss"], label="Entrenamiento")
    ax.plot(epocas, historia.history["val_loss"], label="Validacion")
    ax.set(title="Perdida Huber por parches", xlabel="Epoca", ylabel="Huber")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUTA_EVALUACION / "curva_parches.png", dpi=160)
    plt.close(fig)


def guardar_comparacion(
    parches: keras.Model,
    directo: keras.Model,
    residual: keras.Model,
    prueba: np.ndarray,
    interpolacion: str,
    nombre: str,
) -> None:
    fig, ejes = plt.subplots(7, 5, figsize=(14, 20))
    titulos = ("Limpia", "Con ruido", "Directo", "Residual", "Por parches")
    for fila, nivel in enumerate(NIVELES):
        limpia = prueba[fila : fila + 1]
        ruidosa = ruido(limpia, nivel, 2000 + fila)
        grupos = (
            limpia,
            ruidosa,
            predecir_completo(directo, ruidosa),
            predecir_completo(residual, ruidosa),
            restaurar_lote_parches(parches, ruidosa),
        )
        for columna, grupo in enumerate(grupos):
            ejes[fila, columna].imshow(grupo[0], interpolation=interpolacion)
            if fila == 0:
                ejes[fila, columna].set_title(titulos[columna])
            if columna == 0:
                ejes[fila, columna].set_ylabel(f"Ruido {nivel:.2f}")
            ejes[fila, columna].set_xticks([])
            ejes[fila, columna].set_yticks([])
    fig.tight_layout()
    fig.savefig(RUTA_EVALUACION / nombre, dpi=160)
    plt.close(fig)


def guardar_resultados(
    resultados: list[dict[str, float | str]], resumen: dict
) -> None:
    RUTA_EVALUACION.mkdir(parents=True, exist_ok=True)
    (RUTA_EVALUACION / "resultados_parches.json").write_text(
        json.dumps({"resultados": resultados, "resumen": resumen}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (RUTA_EVALUACION / "resultados_parches.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resultados[0]))
        escritor.writeheader()
        escritor.writerows(resultados)
    (RUTA_EVALUACION / "resumen_parches.txt").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    args = argumentos()
    configurar(args.seed)
    x_train, x_test = cargar_cifar10()
    modelo = construir_modelo()
    datos_estimados = estimacion(modelo, args.batch_size)
    modelo.summary()
    print("Estimacion:", datos_estimados)

    if args.short_test:
        train_images = x_train[:5000]
        val_images = x_train[5000:6000]
        patches = min(args.patches_per_image, 2)
        train = crear_dataset(train_images, patches, args.batch_size, args.seed, True)
        val = crear_dataset(val_images, 1, args.batch_size, args.seed + 1, False)
        historia, monitor, segundos = entrenar(
            modelo, train, val, 2, RUTA_MODELO_PRUEBA, True
        )
        print(
            json.dumps(
                {
                    "perdida_inicial": historia.history["loss"][0],
                    "perdida_final": historia.history["loss"][-1],
                    "segundos": segundos,
                    "segundos_por_epoca": monitor.segundos_epoca,
                    "pico_ram_mb": monitor.pico_mb,
                    "parches_por_epoca": len(train_images) * patches,
                },
                indent=2,
            )
        )
        return

    if args.train:
        indices = np.random.default_rng(args.seed).permutation(len(x_train))
        train_images = x_train[indices[:45000]]
        val_images = x_train[indices[45000:]]
        train = crear_dataset(
            train_images, args.patches_per_image, args.batch_size, args.seed, True
        )
        val = crear_dataset(val_images, 1, args.batch_size, args.seed + 1, False)
        historia, monitor, segundos = entrenar(
            modelo, train, val, min(args.epochs, 30), RUTA_MODELO, False
        )
        RUTA_EVALUACION.mkdir(parents=True, exist_ok=True)
        guardar_curva(historia)
        entrenamiento = {
            "epocas_ejecutadas": len(historia.history["loss"]),
            "mejor_epoca": int(np.argmin(historia.history["val_loss"])) + 1,
            "segundos_entrenamiento": segundos,
            "perdida_final": historia.history["loss"][-1],
            "perdida_validacion_final": historia.history["val_loss"][-1],
            "pico_ram_mb": monitor.pico_mb,
            "segundos_por_epoca": monitor.segundos_epoca,
            "parches_por_epoca": len(train_images) * args.patches_per_image,
            **datos_estimados,
        }
        (RUTA_EVALUACION / "entrenamiento_parches.json").write_text(
            json.dumps(entrenamiento, indent=2), encoding="utf-8"
        )

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(f"No existe el modelo final: {RUTA_MODELO}")
    parches = keras.models.load_model(RUTA_MODELO, compile=False)
    directo = keras.models.load_model(RUTA_DIRECTO, compile=False)
    residual = keras.models.load_model(RUTA_RESIDUAL, compile=False)
    resultados = evaluar_modelos(
        parches, directo, residual, x_test, args.evaluation_limit, args.seed
    )
    externos, grande = evaluar_externas(parches, args.seed)
    resultados.extend(externos)
    entrenamiento_path = RUTA_EVALUACION / "entrenamiento_parches.json"
    entrenamiento = (
        json.loads(entrenamiento_path.read_text(encoding="utf-8"))
        if entrenamiento_path.exists()
        else {}
    )
    resumen = {
        "arquitectura": ARQUITECTURA,
        "perdida": "Huber",
        "parche": [8, 8, 3],
        "stride": STRIDE,
        "entrenamiento": entrenamiento,
        "prueba_resolucion_original": grande,
    }
    guardar_resultados(resultados, resumen)
    guardar_comparacion(
        parches, directo, residual, x_test, "nearest", "comparacion_parches_pixeles.png"
    )
    guardar_comparacion(
        parches, directo, residual, x_test, "bilinear", "comparacion_parches_suavizada.png"
    )


if __name__ == "__main__":
    main()
