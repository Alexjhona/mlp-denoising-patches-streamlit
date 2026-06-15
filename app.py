"""Interfaz sencilla para restaurar imágenes con un Autoencoder MLP."""

from __future__ import annotations

import hashlib
import os
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

from mlp_parches_utils import (
    DIMENSION_PARCHE,
    STRIDE,
    TAMANO_PARCHE,
    restaurar_imagen_por_parches,
)
from ruido_utils import SEMILLA_RUIDO, agregar_ruido


RAIZ = Path(__file__).resolve().parent
RUTA_MODELO_PARCHES = RAIZ / "models" / "modelo_mlp_parches.keras"
RUTA_CURVA = RAIZ / "evaluacion_mlp_parches" / "curva_parches.png"
TAMANO_VISTA = 300
DIMENSION_MAXIMA = 512
BATCH_INFERENCIA = 1024


st.set_page_config(
    page_title="Restauración de imágenes con ruido",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --azul: #102a43;
        --azul-claro: #eaf1f8;
        --coral: #ef5b5b;
        --coral-oscuro: #d94848;
        --texto: #243b53;
        --suave: #52667a;
        --fondo: #f4f6f9;
        --borde: #d9e2ec;
        --verde: #176b45;
        --verde-fondo: #e9f7ef;
        --naranja: #8a5200;
        --naranja-fondo: #fff4dd;
    }

    .stApp {
        background: var(--fondo);
        color: var(--texto);
    }

    .block-container {
        max-width: 980px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: rgba(244, 246, 249, 0.92);
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .cabecera {
        text-align: center;
        margin: 0 auto 1rem auto;
        max-width: 800px;
    }

    .cabecera h1 {
        color: var(--azul);
        font-size: clamp(2rem, 5vw, 3rem);
        line-height: 1.08;
        letter-spacing: -0.035em;
        margin: 0 0 0.45rem 0;
    }

    .cabecera h2 {
        color: #315b7d;
        font-size: clamp(1rem, 2.3vw, 1.25rem);
        font-weight: 700;
        margin: 0 0 0.65rem 0;
    }

    .cabecera p {
        color: var(--suave);
        font-size: 1rem;
        line-height: 1.55;
        margin: 0 auto;
        max-width: 720px;
    }

    .advertencia {
        max-width: 760px;
        margin: 0.9rem auto 1.25rem auto;
        padding: 0.65rem 0.85rem;
        color: #684b00;
        background: #fff8e7;
        border: 1px solid #efd797;
        border-radius: 10px;
        text-align: center;
        font-size: 0.87rem;
    }

    .titulo-paso {
        color: var(--azul);
        font-size: 1.28rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
    }

    .texto-paso {
        color: var(--suave);
        font-size: 0.92rem;
        margin: 0 0 0.8rem 0;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: var(--borde) !important;
        border-radius: 15px;
        box-shadow: 0 8px 24px rgba(16, 42, 67, 0.07);
    }

    [data-testid="stFileUploader"] {
        color: var(--texto);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #f8fafc;
        border-color: #b8c7d9;
        border-radius: 11px;
    }

    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] small {
        color: var(--texto) !important;
    }

    [role="radiogroup"] label,
    [role="radiogroup"] p,
    [data-testid="stSlider"] label,
    [data-testid="stSlider"] p {
        color: var(--texto) !important;
    }

    [data-testid="stSlider"] div[role="slider"] {
        background: var(--coral) !important;
        border-color: var(--coral) !important;
    }

    .stButton > button {
        min-height: 2.8rem;
        border-radius: 10px;
        border: 1px solid var(--azul);
        color: var(--azul) !important;
        background: #ffffff;
        font-weight: 750;
    }

    .stButton > button:hover {
        color: var(--azul) !important;
        background: var(--azul-claro);
        border-color: #315b7d;
    }

    .stButton > button[kind="primary"] {
        min-height: 3.2rem;
        background: var(--coral) !important;
        border-color: var(--coral) !important;
        color: #ffffff !important;
        font-size: 1.05rem;
        box-shadow: 0 7px 18px rgba(239, 91, 91, 0.24);
    }

    .stButton > button[kind="primary"]:hover {
        background: var(--coral-oscuro) !important;
        border-color: var(--coral-oscuro) !important;
        color: #ffffff !important;
    }

    [data-testid="stDownloadButton"] > button {
        border-radius: 10px;
        border: 1px solid var(--azul);
        background: var(--azul);
        color: #ffffff !important;
        font-weight: 750;
    }

    [data-testid="stDownloadButton"] > button:hover {
        background: #1f4e79;
        border-color: #1f4e79;
        color: #ffffff !important;
    }

    .titulo-imagen {
        color: var(--azul);
        text-align: center;
        font-size: 1.05rem;
        font-weight: 800;
        margin: 0.1rem 0 0.55rem 0;
    }

    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    [data-testid="stImage"] img {
        border: 1px solid #d4dee9;
        border-radius: 9px;
    }

    div[data-testid="stMetric"] {
        min-height: 112px;
        background: #ffffff;
        border: 1px solid var(--borde);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 5px 15px rgba(16, 42, 67, 0.05);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: var(--suave) !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {
        color: var(--azul) !important;
        font-weight: 800 !important;
    }

    .estado-ok,
    .estado-aviso,
    .sin-metrica {
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin: 0.75rem 0 0.2rem 0;
        font-weight: 700;
    }

    .estado-ok {
        color: var(--verde);
        background: var(--verde-fondo);
        border: 1px solid #a9ddbf;
    }

    .estado-aviso {
        color: var(--naranja);
        background: var(--naranja-fondo);
        border: 1px solid #ebcb8b;
    }

    .sin-metrica {
        color: var(--texto);
        background: var(--azul-claro);
        border: 1px solid #c7d8e8;
        font-weight: 600;
    }

    [data-testid="stExpander"] {
        background: #ffffff;
        border-color: var(--borde) !important;
        border-radius: 11px !important;
        margin-top: 1rem;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--azul) !important;
        font-weight: 800 !important;
    }

    .stMarkdown p,
    .stMarkdown li {
        color: var(--texto);
    }

    @media (max-width: 700px) {
        .block-container {
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .cabecera h1 {
            font-size: 2rem;
        }
        div[data-testid="stMetric"] {
            min-height: 98px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cargar_modelo(ruta_modelo: str) -> keras.Model:
    modelo = keras.models.load_model(ruta_modelo, compile=False)
    if modelo.input_shape != (None, DIMENSION_PARCHE):
        raise ValueError(
            f"Entrada incompatible: {modelo.input_shape}; se esperaba (None, 192)."
        )
    if modelo.output_shape != (None, DIMENSION_PARCHE):
        raise ValueError(
            f"Salida incompatible: {modelo.output_shape}; se esperaba (None, 192)."
        )
    capas = [capa.__class__.__name__ for capa in modelo.layers]
    if any(nombre not in {"InputLayer", "Dense"} for nombre in capas):
        raise ValueError(
            "El modelo contiene capas distintas de InputLayer y Dense: "
            + ", ".join(capas)
        )
    return modelo


def procesar_imagen_subida(
    contenido: bytes,
) -> tuple[np.ndarray, tuple[int, int], bool]:
    with Image.open(BytesIO(contenido)) as imagen:
        imagen_rgb = imagen.convert("RGB")
        resolucion_original = imagen_rgb.size
        reducida = max(imagen_rgb.size) > DIMENSION_MAXIMA
        if reducida:
            imagen_rgb.thumbnail(
                (DIMENSION_MAXIMA, DIMENSION_MAXIMA),
                Image.Resampling.LANCZOS,
            )
        imagen_normalizada = np.asarray(imagen_rgb, dtype=np.float32) / 255.0
        return imagen_normalizada, resolucion_original, reducida


def preparar_vista(
    imagen: np.ndarray,
    tamano: int = TAMANO_VISTA,
    vista_suavizada: bool = True,
) -> Image.Image:
    imagen_uint8 = np.clip(imagen * 255.0, 0, 255).astype(np.uint8)
    imagen_pil = Image.fromarray(imagen_uint8, mode="RGB")
    remuestreo = (
        Image.Resampling.BILINEAR
        if vista_suavizada
        else Image.Resampling.NEAREST
    )
    imagen_pil.thumbnail((tamano, tamano), remuestreo)
    lienzo = Image.new("RGB", (tamano, tamano), color=(248, 250, 252))
    posicion = (
        (tamano - imagen_pil.width) // 2,
        (tamano - imagen_pil.height) // 2,
    )
    lienzo.paste(imagen_pil, posicion)
    return lienzo


def convertir_png(imagen: np.ndarray) -> bytes:
    buffer = BytesIO()
    imagen_uint8 = np.clip(imagen * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(imagen_uint8, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def limpiar_resultados() -> None:
    st.session_state.imagen_ruidosa = None
    st.session_state.imagen_restaurada = None
    st.session_state.nivel_ruido_aplicado = None
    st.session_state.cantidad_parches = None
    st.session_state.tiempo_inferencia = None


def inicializar_estado() -> None:
    valores = {
        "archivo_id": None,
        "imagen_cargada": None,
        "imagen_original": None,
        "imagen_ruidosa": None,
        "imagen_restaurada": None,
        "tipo_imagen": "Imagen limpia",
        "tipo_aplicado": "Imagen limpia",
        "nivel_ruido": 0.20,
        "nivel_ruido_aplicado": None,
        "resolucion_original": None,
        "resolucion_utilizada": None,
        "imagen_reducida": False,
        "cantidad_parches": None,
        "tiempo_inferencia": None,
        "vista_resultado": "Vista suavizada",
    }
    for clave, valor in valores.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def mostrar_tarjeta_imagen(
    columna,
    titulo: str,
    imagen: np.ndarray,
    vista_suavizada: bool = True,
) -> None:
    with columna:
        with st.container(border=True):
            st.markdown(
                f'<div class="titulo-imagen">{titulo}</div>',
                unsafe_allow_html=True,
            )
            st.image(
                preparar_vista(
                    imagen,
                    vista_suavizada=vista_suavizada,
                ),
                width=TAMANO_VISTA,
            )


inicializar_estado()

st.markdown(
    """
    <div class="cabecera">
      <h1>Restauración de imágenes con ruido</h1>
      <h2>Autoencoder MLP por parches para imágenes RGB</h2>
      <p>
        Sube una imagen con ruido o agrega ruido artificial a una imagen limpia.
        Luego utiliza el modelo para generar una versión reconstruida.
      </p>
    </div>
    <div class="advertencia">
      El modelo procesa parches superpuestos de 8 × 8 píxeles y conserva la
      resolución de la imagen procesada. Es una demostración académica y no
      una herramienta profesional.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown('<div class="titulo-paso">1. Cargar imagen</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="texto-paso">Selecciona un archivo JPG, JPEG o PNG.</div>',
        unsafe_allow_html=True,
    )
    archivo = st.file_uploader(
        "Subir imagen",
        type=["jpg", "jpeg", "png"],
    )

    if archivo is not None:
        contenido = archivo.getvalue()
        archivo_id = hashlib.sha256(contenido).hexdigest()
        if archivo_id != st.session_state.archivo_id:
            try:
                (
                    imagen_procesada,
                    resolucion_original,
                    imagen_reducida,
                ) = procesar_imagen_subida(contenido)
            except (UnidentifiedImageError, OSError, ValueError) as error:
                st.error(f"El archivo no pudo procesarse como imagen: {error}")
                st.stop()

            st.session_state.archivo_id = archivo_id
            st.session_state.imagen_cargada = imagen_procesada
            st.session_state.resolucion_original = resolucion_original
            st.session_state.resolucion_utilizada = (
                imagen_procesada.shape[1],
                imagen_procesada.shape[0],
            )
            st.session_state.imagen_reducida = imagen_reducida
            st.session_state.imagen_restaurada = None
            st.session_state.nivel_ruido_aplicado = None
            st.session_state.cantidad_parches = None
            st.session_state.tiempo_inferencia = None
            st.session_state.tipo_aplicado = st.session_state.tipo_imagen
            if st.session_state.tipo_imagen == "Imagen limpia":
                st.session_state.imagen_original = imagen_procesada.copy()
                st.session_state.imagen_ruidosa = None
            else:
                st.session_state.imagen_original = None
                st.session_state.imagen_ruidosa = imagen_procesada.copy()

        st.markdown(
            '<div class="titulo-imagen">Vista previa</div>',
            unsafe_allow_html=True,
        )
        st.image(
            preparar_vista(st.session_state.imagen_cargada, 260),
            width=260,
        )
        alto_procesado, ancho_procesado = st.session_state.imagen_cargada.shape[:2]
        st.caption(
            f"Resolución utilizada: {ancho_procesado} × {alto_procesado} píxeles."
        )
        if st.session_state.imagen_reducida:
            ancho_original, alto_original = st.session_state.resolucion_original
            st.info(
                "La imagen se redujo proporcionalmente desde "
                f"{ancho_original} × {alto_original} hasta "
                f"{ancho_procesado} × {alto_procesado} píxeles para mantener "
                "un uso seguro de memoria y tiempo."
            )

        tipo = st.radio(
            "¿Qué tipo de imagen estás subiendo?",
            ("Imagen limpia", "Imagen que ya tiene ruido"),
            key="tipo_imagen",
            horizontal=True,
        )

        if tipo != st.session_state.tipo_aplicado:
            st.session_state.tipo_aplicado = tipo
            st.session_state.imagen_restaurada = None
            st.session_state.nivel_ruido_aplicado = None
            st.session_state.cantidad_parches = None
            st.session_state.tiempo_inferencia = None
            if tipo == "Imagen limpia":
                st.session_state.imagen_original = (
                    st.session_state.imagen_cargada.copy()
                )
                st.session_state.imagen_ruidosa = None
            else:
                st.session_state.imagen_original = None
                st.session_state.imagen_ruidosa = st.session_state.imagen_cargada.copy()

if archivo is None:
    st.info("Sube una imagen para comenzar la demostración.")
else:
    if st.session_state.tipo_imagen == "Imagen limpia":
        with st.container(border=True):
            st.markdown(
                '<div class="titulo-paso">2. Agregar ruido opcional</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="texto-paso">La semilla es fija para que el resultado sea reproducible.</div>',
                unsafe_allow_html=True,
            )
            nivel_ruido = st.slider(
                "Cantidad de ruido",
                min_value=0.00,
                max_value=0.60,
                step=0.02,
                format="%.2f",
                key="nivel_ruido",
            )
            st.caption(f"Nivel seleccionado: {nivel_ruido:.2f}")

            nivel_aplicado = st.session_state.nivel_ruido_aplicado
            if nivel_aplicado is not None and not np.isclose(
                nivel_ruido, nivel_aplicado
            ):
                limpiar_resultados()
                st.info(
                    "El nivel cambió. Pulsa «Agregar ruido» para preparar "
                    "una nueva imagen con ese valor."
                )

            if st.button("Agregar ruido", use_container_width=True):
                if np.isclose(nivel_ruido, 0.0):
                    st.session_state.imagen_ruidosa = (
                        st.session_state.imagen_original.copy()
                    )
                else:
                    st.session_state.imagen_ruidosa = agregar_ruido(
                        st.session_state.imagen_original,
                        nivel_ruido,
                    )
                st.session_state.imagen_restaurada = None
                st.session_state.nivel_ruido_aplicado = float(nivel_ruido)
                st.session_state.cantidad_parches = None
                st.session_state.tiempo_inferencia = None

            if st.session_state.nivel_ruido_aplicado is not None:
                st.success(
                    "Nivel de ruido aplicado realmente: "
                    f"{st.session_state.nivel_ruido_aplicado:.2f}"
                )

        if (
            st.session_state.imagen_original is not None
            and st.session_state.imagen_ruidosa is not None
            and st.session_state.imagen_restaurada is None
        ):
            st.markdown(
                '<div class="titulo-paso">Imagen preparada</div>',
                unsafe_allow_html=True,
            )
            columnas_previa = st.columns(2, gap="large")
            mostrar_tarjeta_imagen(
                columnas_previa[0],
                "Imagen original",
                st.session_state.imagen_original,
            )
            mostrar_tarjeta_imagen(
                columnas_previa[1],
                "Imagen con ruido",
                st.session_state.imagen_ruidosa,
            )

    st.markdown(
        '<div class="titulo-paso">3. Limpiar imagen</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="texto-paso">El modelo se carga para realizar únicamente la reconstrucción.</div>',
        unsafe_allow_html=True,
    )
    if st.button("✨ Limpiar imagen", type="primary", use_container_width=True):
        imagen_preparada = st.session_state.imagen_ruidosa
        if imagen_preparada is None:
            st.warning(
                "Primero agrega ruido a la imagen limpia o indica que la imagen "
                "subida ya contiene ruido."
            )
        elif not RUTA_MODELO_PARCHES.exists():
            st.error(
                "No se encontró el modelo por parches en "
                f"{RUTA_MODELO_PARCHES}."
            )
        else:
            with st.spinner("Reconstruyendo la imagen..."):
                try:
                    modelo = cargar_modelo(str(RUTA_MODELO_PARCHES))
                    resultado = restaurar_imagen_por_parches(
                        modelo,
                        np.asarray(imagen_preparada, dtype=np.float32),
                        batch_size=BATCH_INFERENCIA,
                        tamano=TAMANO_PARCHE,
                        stride=STRIDE,
                    )
                except (OSError, ValueError) as error:
                    st.error(f"No fue posible cargar o utilizar el modelo: {error}")
                else:
                    st.session_state.imagen_restaurada = resultado.imagen
                    st.session_state.cantidad_parches = resultado.cantidad_parches
                    st.session_state.tiempo_inferencia = resultado.segundos

if st.session_state.imagen_restaurada is not None:
    st.markdown(
        '<div class="titulo-paso">4. Resultado</div>',
        unsafe_allow_html=True,
    )
    vista_resultado = st.radio(
        "Modo de visualización",
        ("Vista suavizada", "Vista de píxeles"),
        key="vista_resultado",
        horizontal=True,
    )
    vista_suavizada = vista_resultado == "Vista suavizada"

    if st.session_state.imagen_original is not None:
        columnas_resultado = st.columns(3, gap="large")
        mostrar_tarjeta_imagen(
            columnas_resultado[0],
            "Imagen original",
            st.session_state.imagen_original,
            vista_suavizada,
        )
        mostrar_tarjeta_imagen(
            columnas_resultado[1],
            "Imagen con ruido",
            st.session_state.imagen_ruidosa,
            vista_suavizada,
        )
        mostrar_tarjeta_imagen(
            columnas_resultado[2],
            "Imagen restaurada",
            st.session_state.imagen_restaurada,
            vista_suavizada,
        )
    else:
        columnas_resultado = st.columns(2, gap="large")
        mostrar_tarjeta_imagen(
            columnas_resultado[0],
            "Imagen de entrada",
            st.session_state.imagen_ruidosa,
            vista_suavizada,
        )
        mostrar_tarjeta_imagen(
            columnas_resultado[1],
            "Imagen restaurada",
            st.session_state.imagen_restaurada,
            vista_suavizada,
        )

    alto_resultado, ancho_resultado = st.session_state.imagen_restaurada.shape[:2]
    st.caption(
        "El modelo procesa parches superpuestos de 8 × 8 píxeles y conserva "
        "la resolución de la imagen procesada."
    )
    datos_inferencia = st.columns(3)
    datos_inferencia[0].metric(
        "Resolución procesada",
        f"{ancho_resultado} × {alto_resultado}",
    )
    datos_inferencia[1].metric(
        "Cantidad de parches",
        f"{st.session_state.cantidad_parches:,}".replace(",", " "),
    )
    datos_inferencia[2].metric(
        "Tiempo de restauración",
        f"{st.session_state.tiempo_inferencia:.3f} s",
    )
    st.caption(f"Modelo utilizado: {RUTA_MODELO_PARCHES.name}.")

    _, columna_descarga, _ = st.columns([1, 1.35, 1])
    with columna_descarga:
        st.download_button(
            "Descargar imagen restaurada",
            data=convertir_png(st.session_state.imagen_restaurada),
            file_name="imagen_restaurada.png",
            mime="image/png",
            use_container_width=True,
        )

    if st.session_state.imagen_original is not None:
        mse_antes = float(
            np.mean(
                (
                    st.session_state.imagen_ruidosa
                    - st.session_state.imagen_original
                )
                ** 2
            )
        )
        mse_despues = float(
            np.mean(
                (
                    st.session_state.imagen_restaurada
                    - st.session_state.imagen_original
                )
                ** 2
            )
        )
        mae_antes = float(
            np.mean(
                np.abs(
                    st.session_state.imagen_ruidosa
                    - st.session_state.imagen_original
                )
            )
        )
        mae_despues = float(
            np.mean(
                np.abs(
                    st.session_state.imagen_restaurada
                    - st.session_state.imagen_original
                )
            )
        )
        reduccion = mse_antes - mse_despues
        porcentaje = (
            reduccion / mse_antes * 100.0
            if mse_antes > np.finfo(np.float32).eps
            else None
        )

        st.markdown(
            '<div class="titulo-paso">Métricas</div>',
            unsafe_allow_html=True,
        )
        metricas = st.columns(3)
        metricas[0].metric("MSE antes de restaurar", f"{mse_antes:.5f}")
        metricas[1].metric("MSE después de restaurar", f"{mse_despues:.5f}")
        metricas[2].metric(
            "Mejora numérica del MSE",
            f"{reduccion:+.5f}" if porcentaje is not None else "No se agregó ruido",
        )
        metricas_mae = st.columns(2)
        metricas_mae[0].metric("MAE antes de restaurar", f"{mae_antes:.5f}")
        metricas_mae[1].metric("MAE después de restaurar", f"{mae_despues:.5f}")

        if porcentaje is None:
            st.info(
                "No se agregó ruido. El modelo modificó la imagen limpia con "
                f"un MSE de {mse_despues:.5f} y un MAE de {mae_despues:.5f}."
            )
        elif mse_despues < mse_antes:
            st.markdown(
                '<div class="estado-ok">● La restauración disminuyó el error.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="estado-aviso">● En este ejemplo el modelo no disminuyó el error.</div>',
                unsafe_allow_html=True,
            )
        st.caption(
            "Una reducción del MSE no garantiza una imagen perfectamente "
            "nítida, pero indica que los píxeles reconstruidos están "
            "numéricamente más cerca de la referencia limpia."
        )
    else:
        st.markdown(
            """
            <div class="sin-metrica">
              La imagen se procesó directamente. No existe una referencia
              limpia para calcular el MSE, el MAE ni una mejora real.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Ver información del modelo"):
        st.markdown(
            f"""
            - **Modelo:** Autoencoder MLP por parches.
            - **Archivo:** `{RUTA_MODELO_PARCHES.name}`.
            - **Arquitectura:** 192 → 768 → 768 → 192.
            - **Tamaño de parche:** 8 × 8 × 3.
            - **Stride:** 4.
            - **Parámetros:** 886 464.
            - **Pérdida de entrenamiento:** Huber.
            - **Optimizador:** Adam.
            - **Épocas:** 30.
            - **Pérdida final:** 0.001603.
            - **Validación final:** 0.001627.
            - **Solo utiliza capas Dense.**
            - **No utiliza CNN, Conv2D ni MaxPooling.**
            - **Los parches superpuestos se promedian para evitar líneas.**
            - **Puede conservar la resolución de la imagen procesada.**
            """
        )
        if RUTA_CURVA.exists():
            st.image(
                str(RUTA_CURVA),
                caption="Curva de entrenamiento y validación",
                use_container_width=True,
            )
        else:
            st.info("La curva de entrenamiento no está disponible.")
        st.caption(
            "Limitación: las reconstrucciones todavía pueden suavizar detalles "
            "finos y no equivalen a una restauración profesional."
        )
