# NeuroLens-AI

[![CI](https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MONAI-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Segmentación semántica **3D** de tumores cerebrales en resonancia magnética (BraTS 2020/2021) con **SegResNet** (MONAI/PyTorch). Entrada: 4 modalidades (FLAIR, T1ce, T1, T2). Salida: 3 regiones clínicas superpuestas.

<p align="center"><img src="docs/dashboard_segmentation.png" width="96%" alt="Dashboard de NeuroLens-AI: tres vistas, métricas y perfil del tumor"></p>

> **Aviso médico.** Proyecto educativo y de investigación. No es un dispositivo médico y no debe usarse para diagnóstico, pronóstico ni decisiones clínicas.

| Canal | Región | Etiquetas BraTS |
|---|---|---|
| 0 | WT · Whole Tumor | 1, 2, 4 |
| 1 | TC · Tumor Core | 1, 4 |
| 2 | ET · Enhancing Tumor | 4 |

## Resultados

Test set de BraTS 2020: 56 pacientes (15 %), evaluado **una sola vez por configuración**. Media [IC95 % bootstrap por paciente] y mediana. Configuración final: promedio de 4 pasadas con flips y descarte del ET si se predicen menos de 1500 vóxeles, elegida **solo con validación**.

| Región | Dice (media) | Dice (mediana) | HD95 mediana (mm) | Error de volumen, mediana (cm³) |
|---|---|---|---|---|
| WT | 0.876 [0.846, 0.900] | 0.909 | 4.3 | 6.0 |
| TC | 0.800 [0.736, 0.854] | 0.889 | 4.2 | 2.8 |
| ET | 0.717 [0.638, 0.786] | 0.816 | 2.2 | 2.1 |

- **Línea base** (una sola pasada, sin posproceso; la primera evaluación del test): WT 0.873, TC 0.800, ET 0.750. Las mejoras de la configuración final son **pequeñas**: WT +0.003 (IC95 % pareado [+0.001, +0.006]), TC sin cambio, y ET no concluyente ([−0.05, +0.07]).
- **ET:** se calcula sobre los 54 pacientes con ET en el ground truth (0.717; era 0.750 en la línea base). El filtro de tamaño elimina los 2 falsos positivos sobre pacientes sin ET (contando esos casos, Dice de ET 0.727 frente a 0.723), pero también borra algún ET real muy pequeño. No elegí la configuración por el resultado del test: la regla se fijó en validación y se mantiene.
- **HD95:** la media está dominada por pocos casos malos (WT 14.9 mm, TC 8.6 mm, ET 4.8 mm); la mediana es la cifra representativa.
- **Volumen:** correlación de Pearson entre volumen estimado y real de 0.96 (WT), 0.89 (TC) y 0.90 (ET).

**Variabilidad entre semillas.** Se entrenaron 3 semillas (42, 1 y 2) con la misma partición de pacientes y la misma configuración final, y cada una se evaluó una sola vez en test. Se reportan las tres, sin elegir la mejor. La tabla de arriba corresponde a la semilla 42.

| Región | Dice, media ± desviación (3 semillas) | Por semilla (42 / 1 / 2) | HD95 mediana (mm) |
|---|---|---|---|
| WT | 0.871 ± 0.004 | 0.876 / 0.867 / 0.870 | 4.2 ± 0.6 |
| TC | 0.808 ± 0.008 | 0.800 / 0.808 / 0.816 | 4.0 ± 0.2 |
| ET | 0.736 ± 0.018 | 0.717 / 0.738 / 0.753 | 2.1 ± 0.1 |

La desviación es entre semillas de entrenamiento sobre los mismos 56 pacientes de test; no incluye la incertidumbre por la muestra de pacientes (para eso están los IC95 % de arriba). La semilla publicada (42) es la más baja en ET.

**Validación externa (BraTS-Africa, 95 gliomas, centros de Nigeria).** Mismos pesos y misma configuración, sin reentrenar; protocolo publicado antes de ejecutar. Media de 3 semillas:

| Región | Dice interno | Dice externo | HD95 mediana externa (mm) |
|---|---|---|---|
| WT | 0.871 | 0.864 | 4.9 |
| TC | 0.808 | 0.731 | 7.6 |
| ET | 0.736 | 0.738 | 3.6 |

WT y ET se mantienen; TC cae y el volumen estimado es menos fiable fuera de BraTS 2020. Detalle en [docs/EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md).

Detalle, comparación pareada y limitaciones en [docs/RESULTS.md](docs/RESULTS.md); dónde y por qué falla el modelo, en [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md). Datos crudos en `reports/` (`metrics.json`, `metrics_baseline.json`, `val_sweep*.json`).

## Arquitectura del pipeline

```mermaid
flowchart LR
    A[BraTS .nii/.nii.gz<br/>4 modalidades] --> B[Split por paciente<br/>70/15/15, seed fija]
    B --> C[Train: parches 128³<br/>pos/neg + aug en GPU]
    C --> D[SegResNet 3D<br/>DiceCE + AdamW + AMP + EMA]
    D --> E[Pesos fp16<br/>models/]
    B --> F[Test: 1 sola evaluación]
    E --> F
    F --> G[reports/metrics.json<br/>Dice, HD95, volúmenes, IC95%]
    E --> H[samples.py<br/>casos .npz fp16]
    H --> I[Streamlit<br/>axial · coronal · sagital]
```

## Dashboard

Visor interactivo que corre en el navegador (fluido, sin recargar al mover cortes) y en CPU. Tres vistas enlazadas (axial, coronal, sagital) y tres formas de leer el resultado:

- **Segmentación:** máscara real (relleno) frente a predicción (contorno).
- **Errores:** acierto, falso positivo y omitido vóxel a vóxel, por región.
- **Incertidumbre:** "niebla" donde el modelo duda, calculada repitiendo la predicción con la imagen volteada en cada eje.
- **Perfil del tumor:** área por corte (real frente a modelo); se arrastra para recorrer el cerebro, y hay un recorrido animado del tumor.

<p align="center"><img src="docs/dashboard_segmentation.png" width="49%"> <img src="docs/dashboard_uncertainty.png" width="49%"></p>

La incertidumbre es una heurística (desviación típica entre 4 pasadas con flips), no una probabilidad calibrada. Ver [docs/RESULTS.md](docs/RESULTS.md).

## Quickstart

```bash
git clone https://github.com/alvamo14/neurolens-ai.git && cd neurolens-ai
pip install -e ".[dev]"      # instala torch por separado si quieres CPU: ver docs/TRAINING.md
ruff check src tests app notebooks
pytest                       # solo datos sintéticos, sin GPU ni BraTS

# Dashboard (sin modelo): caso sintético de prueba de la interfaz
python -m neurolens.samples --synthetic
streamlit run app/streamlit_app.py
```

Flujo completo con datos reales:

1. **Entrenar** en Kaggle (T4): pega [notebooks/train_kaggle.py](notebooks/train_kaggle.py) en una celda. Guía en [docs/TRAINING.md](docs/TRAINING.md).
2. **Evaluar** una vez: `python -m neurolens.evaluate` → `reports/metrics.json`.
3. **Casos demo**: `python -m neurolens.samples` → `data/sample/*.npz`.
4. **Desplegar**: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) (Hugging Face Spaces, Streamlit Cloud).

## Estructura

```
configs/config.yaml     toda la configuración (rutas, hiperparámetros, semilla)
src/neurolens/          dataset, transforms, model, metrics, evaluate, inference, samples
notebooks/              train_kaggle.py (script autocontenido)
app/streamlit_app.py    dashboard multi-vista
tests/                  leakage, métricas, modelo, inferencia, app (datos sintéticos)
docs/                   METHODOLOGY, TRAINING, DEPLOYMENT
```

## Rigor científico

- Split **por paciente** con semilla fija; IDs guardados en `reports/splits.json`; `tests/test_leakage.py` exige intersecciones vacías.
- El test set solo se usa en `evaluate.py`, que se niega a sobrescribir `metrics.json` sin `--force`.
- ET ausente en el ground truth se reporta aparte, sin ocultarlo en la media.

Detalles y limitaciones: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Datos y licencia

- **Código:** MIT.
- **Datos:** BraTS tiene sus propias condiciones de uso (según la edición, licencia Creative Commons de tipo no comercial; revisa la de la versión que uses). El dataset completo **no** se incluye. Sí se incluyen 8 casos de test recortados y convertidos a `.npz` en `data/sample/`, solo para la demo: son datos derivados de BraTS y mantienen las condiciones del original. Si las condiciones no te encajan, borra esa carpeta y genera los tuyos con `python -m neurolens.samples`.
- **Cita:** si usas estos resultados o BraTS, cita los artículos del desafío (Menze et al., IEEE TMI 2015; Bakas et al., Scientific Data 2017; Bakas et al., arXiv:1811.02629).
- Los pesos entrenados solo han visto datos de entrenamiento de BraTS 2020.
