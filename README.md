# NeuroLens-AI

[![CI](https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MONAI-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Segmentación semántica **3D** de tumores cerebrales en resonancia magnética (BraTS 2020/2021) con **SegResNet** (MONAI/PyTorch). Entrada: 4 modalidades (FLAIR, T1ce, T1, T2). Salida: 3 regiones clínicas superpuestas.

> **Aviso médico.** Proyecto educativo y de investigación. No es un dispositivo médico y no debe usarse para diagnóstico, pronóstico ni decisiones clínicas.

| Canal | Región | Etiquetas BraTS |
|---|---|---|
| 0 | WT · Whole Tumor | 1, 2, 4 |
| 1 | TC · Tumor Core | 1, 4 |
| 2 | ET · Enhancing Tumor | 4 |

## Resultados

Test set (15 % de pacientes, evaluado una sola vez). Valores: media [IC95 % bootstrap por paciente].

| Región | Dice | HD95 (mm) |
|---|---|---|
| WT | [pendiente de entrenamiento] | [pendiente de entrenamiento] |
| TC | [pendiente de entrenamiento] | [pendiente de entrenamiento] |
| ET | [pendiente de entrenamiento] | [pendiente de entrenamiento] |

Los números finales se rellenan desde `reports/metrics.json` tras entrenar en Kaggle.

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

## Licencia

MIT. Los datos BraTS tienen sus propias condiciones de uso: no se incluyen en este repositorio.
