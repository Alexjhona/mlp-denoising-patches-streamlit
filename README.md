# Restauración de imágenes con ruido mediante un MLP por parches

## Descripción

Aplicación web desarrollada con Python y Streamlit para agregar ruido gaussiano
a una imagen y restaurarla mediante un Autoencoder MLP que procesa parches RGB
superpuestos. El proyecto tiene fines académicos y permite observar tanto el
resultado visual como las métricas numéricas de reconstrucción.

## Características

- Carga de imágenes JPG, JPEG y PNG.
- Generación reproducible de ruido gaussiano.
- Restauración mediante un MLP compuesto exclusivamente por capas Dense.
- Conservación proporcional de la resolución hasta 512 píxeles.
- Vista suavizada y vista de píxeles.
- Métricas MSE y MAE cuando existe una referencia limpia.
- Descarga de la imagen restaurada como PNG RGB.
- Procesamiento por parches superpuestos para reducir líneas de unión.

## Arquitectura

- Parche: `8 × 8 × 3`.
- Entrada: 192 valores.
- Arquitectura: `192 → 768 → 768 → 192`.
- Stride: 4.
- Parámetros: 886 464.
- Capas: Dense.
- Activación de salida: sigmoid.
- Pérdida: Huber.
- Optimizador: Adam.
- Épocas: 30.
- Pérdida final: 0.001603.
- Validación final: 0.001627.
- Datos de entrenamiento: CIFAR-10.
- No utiliza CNN, Conv2D ni MaxPooling.

## Funcionamiento

```text
Imagen RGB
→ normalización entre 0 y 1
→ extracción de parches superpuestos
→ propagación hacia adelante por el MLP
→ restauración de cada parche
→ promedio de regiones superpuestas
→ eliminación del padding
→ imagen restaurada
```

El modelo trabaja con parches de 8 × 8 píxeles y stride 4. Las regiones
superpuestas se promedian para evitar costuras visibles y la salida conserva la
resolución de la imagen procesada.

## Instalación

En Windows PowerShell:

```powershell
python -m venv ".venv"
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install -r "requirements.txt"
```

## Ejecución

```powershell
python -m streamlit run "app.py"
```

La aplicación estará disponible normalmente en
`http://localhost:8501`.

## Entrenamiento opcional

No es necesario volver a entrenar porque el repositorio incluye:

```text
models/modelo_mlp_parches.keras
```

Para repetir el experimento de entrenamiento:

```powershell
python "entrenar_mlp_parches.py" --train --epochs 30 --batch-size 512 --patches-per-image 4 --evaluation-limit 1000 --seed 42
```

Este proceso puede tardar varios minutos, descargar CIFAR-10 y sobrescribir
`models/modelo_mlp_parches.keras`. Se recomienda respaldar el modelo antes de
ejecutarlo.

## Resultados

### Curva de entrenamiento

![Curva de entrenamiento](evaluacion_mlp_parches/curva_parches.png)

### Comparación visual

![Comparación por píxeles](evaluacion_mlp_parches/comparacion_parches_pixeles.png)

También está disponible una
[comparación suavizada](evaluacion_mlp_parches/comparacion_parches_suavizada.png).

### Resumen de MSE

Evaluación sobre 1 000 imágenes de prueba de CIFAR-10:

| Ruido | Imagen ruidosa | MLP directo | MLP residual | MLP por parches |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.000000 | 0.007894 | 0.000060 | 0.001069 |
| 0.05 | 0.002416 | 0.007949 | 0.002474 | **0.001376** |
| 0.08 | 0.006063 | 0.008026 | 0.006107 | **0.001828** |
| 0.10 | 0.009320 | 0.008107 | 0.009351 | **0.002234** |
| 0.15 | 0.019917 | 0.008396 | 0.019888 | **0.003537** |
| 0.20 | 0.033332 | 0.008881 | 0.033210 | **0.005207** |
| 0.28 | 0.057871 | 0.010203 | 0.057531 | **0.008349** |

En las pruebas de demostración, el modelo por parches redujo el MSE de
0.009955 a 0.002623 con ruido 0.10, y de 0.036474 a 0.006314 con ruido 0.20.
Una reducción numérica del error no garantiza una imagen perfectamente nítida,
pero indica que los píxeles reconstruidos están más cerca de la referencia.

Los resultados completos se encuentran en
[`evaluacion_mlp_parches`](evaluacion_mlp_parches).

## Estructura

```text
.
├── app.py
├── entrenar_mlp_parches.py
├── mlp_parches_utils.py
├── ruido_utils.py
├── requirements.txt
├── models/
│   └── modelo_mlp_parches.keras
├── evaluacion_mlp_parches/
└── imagenes_demo/
```

## Limitaciones

- No recupera información completamente destruida.
- Puede suavizar detalles finos.
- El resultado depende del contenido y del nivel de ruido.
- Las imágenes cuya dimensión mayor supera 512 píxeles se reducen
  proporcionalmente para limitar el consumo de memoria.
- El modelo fue entrenado con imágenes pequeñas de CIFAR-10.
- Es una demostración académica, no una herramienta profesional.

## Autoría y asistencia

El proyecto fue desarrollado con asistencia de Codex para generación de código,
pruebas, entrenamiento y documentación. El diseño del experimento, la revisión
de resultados y la preparación académica fueron realizados por el estudiante.

## Origen y atribución

Este proyecto comenzó como una adaptación académica inspirada en
[GuilhermeSK2/Denoising-Autoencoder-MNIST](https://github.com/GuilhermeSK2/Denoising-Autoencoder-MNIST).

El repositorio de referencia no muestra una licencia explícita. Por ese motivo,
esta publicación no incluye su notebook ni copia sus archivos originales; solo
contiene la implementación nueva del experimento con imágenes RGB, MLP por
parches y Streamlit.
