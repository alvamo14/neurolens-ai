<h1 align="center">🧠 NeuroLens-AI</h1>

<p align="center">
Segmentación <b>3D</b> de tumores cerebrales en resonancia magnética (BraTS)<br>
con <b>SegResNet</b> en PyTorch/MONAI, <b>validación externa</b> en otro continente y un visor 3D en el navegador.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-MONAI-ee4c2c">
  <img alt="Dataset" src="https://img.shields.io/badge/dataset-BraTS%202020-informational">
  <img alt="Dice WT" src="https://img.shields.io/badge/Dice%20WT%20(test)-0.871-brightgreen">
  <img alt="Lint" src="https://img.shields.io/badge/lint-ruff-261230">
  <a href="https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/alvamo14/neurolens-ai/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <a href="https://neurolens2026.streamlit.app/"><img alt="Demo" src="https://img.shields.io/badge/demo-en%20vivo-ff4b4b?logo=streamlit&logoColor=white"></a>
</p>

<p align="center"><b><a href="https://neurolens2026.streamlit.app/">Probar la demo en vivo →</a></b> (la primera carga puede tardar unos segundos si la app estaba dormida)</p>

<p align="center"><img src="docs/demo.gif" alt="Cerebro en 3D girando, con un corte que muestra las tres regiones del tumor" width="540"></p>

> ⚠️ **Aviso médico.** Proyecto de investigación y educativo. No es un producto sanitario, no está validado clínicamente y no debe usarse para diagnosticar ni decidir sobre pacientes.

<p align="center"><img src="docs/ui_desktop.png" alt="Dashboard en escritorio" width="74%"> &nbsp; <img src="docs/ui_mobile.png" alt="Dashboard en móvil" width="21%"></p>

<p align="center"><sub>Caso 115 del test, uno de los que mejor resuelve el modelo. La media está en <a href="#resultados">Resultados</a> y los fallos, en el <a href="docs/ERROR_ANALYSIS.md">análisis de errores</a>.</sub></p>

## Qué hace

- Segmenta el tumor en **tres regiones superpuestas** a partir de 4 modalidades de resonancia (FLAIR, T1ce, T1, T2) y mide su **volumen en cm³**.
- **Validación externa** en 95 gliomas de BraTS-Africa (Nigeria), sin reentrenar y con el protocolo fijado antes de ejecutar.
- **Tres semillas** publicadas, intervalos de confianza por paciente y análisis de dónde y por qué falla.
- **Visor 3D propio** en WebGL2, sin librerías externas: cerebro abierto o transparente, cortes enlazados con las vistas axial, coronal y sagital.
- Mapa de **aciertos y fallos** frente al experto y mapa de **dudas** del modelo.
- El dashboard corre en CPU **sin PyTorch**: lee predicciones ya calculadas de 8 casos reales de test.

| Región | En el visor | Qué incluye | Etiquetas BraTS |
|---|---|---|---|
| WT · *Whole Tumor* | Tumor completo | Todo lo afectado, incluido el edema | 1, 2, 4 |
| TC · *Tumor Core* | Núcleo | La masa principal, sin el edema | 1, 4 |
| ET · *Enhancing Tumor* | Capta contraste | La parte que realza con contraste | 4 |

## Resultados

Dice medio de 3 semillas de entrenamiento, con la misma configuración en ambos conjuntos:

| Región | Test BraTS 2020 (56 pacientes) | Externo BraTS-Africa (95 pacientes) | HD95 mediana, test / externo |
|---|---|---|---|
| **WT** | **0.871 ± 0.004** | **0.864 ± 0.003** | 4.2 / 4.9 mm |
| **TC** | **0.808 ± 0.008** | **0.731 ± 0.023** | 4.0 / 7.6 mm |
| **ET** | **0.736 ± 0.018** | **0.738 ± 0.022** | 2.1 / 3.6 mm |

El error mediano de volumen en test es de 6.0 cm³ (WT), 2.8 (TC) y 2.1 (ET), con la semilla 42, que es la de los pesos incluidos.

Lo que **no** funciona también se publica: fuera de BraTS 2020 el núcleo (TC) cae unos 0.08 y el volumen estimado es menos fiable, y la mejora de la configuración final sobre la línea base es pequeña (WT +0.003) o no concluyente (ET). Todo el detalle está en [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/EXTERNAL_VALIDATION.md`](docs/EXTERNAL_VALIDATION.md) y [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md).

## Visor

| Aciertos y fallos | Cortes enlazados |
|---|---|
| ![Cerebro transparente con los aciertos en verde y los fallos en rosa y azul](docs/ui_errors.png) | ![Cortes axial, coronal y sagital](docs/ui_slices.png) |

- **El tumor:** dónde está y qué partes tiene. Las paredes del corte son la propia resonancia.
- **Aciertos y fallos:** verde, acierto; rosa, marcó de más; azul, se le pasó.
- **Dudas:** dónde cambia la predicción al voltear la imagen. Es una heurística, no una probabilidad calibrada.

La superficie del cerebro se obtiene por umbral y se suaviza solo para visualizarla. Los volúmenes y las métricas salen siempre de las máscaras originales. Los casos incluidos son recortes alrededor del tumor, por eso algunos cerebros tienen lados planos.

## Arquitectura

```mermaid
flowchart LR
    A["BraTS<br/>4 modalidades"] --> B["Split por paciente<br/>70/15/15, semilla fija"]
    B --> C["Kaggle GPU T4<br/>notebooks/train_kaggle.py<br/>parches 128³ · AMP · EMA"]
    C --> D[("models/<br/>SegResNet fp16")]
    B --> S["sweep.py<br/>opciones de inferencia<br/>(solo validación)"]
    D --> S
    S --> F["evaluate.py · external.py<br/>Dice · HD95 · volumen · IC95 %"]
    D --> G["samples.py<br/>8 casos de test (.npz)"]
    G --> H["app/<br/>Streamlit + WebGL2"]
```

SegResNet 3D de 4,7 M de parámetros. Se entrena en Kaggle; los tests y la app corren en CPU. Módulos y convenciones: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Rigor: cero data leakage

El split se hace **por paciente**, nunca por corte ni por parche, y se guarda en `reports/splits.json` (`tests/test_leakage.py` exige intersección vacía). Las opciones de inferencia se eligieron solo en validación, con la regla fijada de antemano. El test se evaluó una vez por configuración, y `evaluate.py` se niega a sobrescribir los resultados sin `--force`. Más en [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Inicio rápido

El repo incluye 8 casos reales de test, así que el dashboard funciona sin descargar BraTS ni instalar PyTorch:

```bash
git clone https://github.com/alvamo14/neurolens-ai.git && cd neurolens-ai
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```

Desarrollo completo (PyTorch, MONAI, tests):

```bash
pip install -e ".[dev]"
pytest                                # 44 tests con datos sintéticos, sin GPU ni BraTS
ruff check src tests app notebooks    # lint
```

El visor 3D necesita un navegador con WebGL2. Sin él, el resto del dashboard sigue funcionando.

## Estructura

```
configs/config.yaml        rutas, hiperparámetros, semilla y opciones de inferencia
src/neurolens/             dataset · transforms · model · inference · sweep
                           evaluate · external · metrics · samples · viewer
app/                       streamlit_app.py (dashboard) · viewer.html (visor 3D y cortes)
notebooks/train_kaggle.py  entrenamiento autocontenido (una celda de Kaggle)
tests/                     pytest con datos sintéticos
models/ · reports/ · data/sample/    pesos, métricas y casos de muestra
docs/                      metodología, resultados, entrenamiento y despliegue
```

## Documentación

| Documento | Contenido |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Protocolo sin leakage, modelo, métricas y limitaciones |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Test, línea base, comparación pareada y variabilidad entre semillas |
| [`docs/EXTERNAL_VALIDATION.md`](docs/EXTERNAL_VALIDATION.md) | Protocolo y resultados en BraTS-Africa |
| [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) | Dónde y por qué falla el modelo |
| [`docs/TRAINING.md`](docs/TRAINING.md) | Entrenar en Kaggle, evaluar y generar los casos de muestra |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Streamlit Community Cloud y Hugging Face Spaces |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) | Módulos, convenciones y flujo de trabajo |

## Limitaciones

Una sola partición de pacientes, sin validación cruzada. La validación externa usa el preprocesado de BraTS (1 mm, sin cráneo), así que no mide el rendimiento sobre imágenes clínicas sin procesar. El modelo solo ha visto gliomas: localiza y mide el tumor, pero no lo diagnostica. Ver [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md#limitaciones).

## Datos, licencia y citas

- **Datos:** BraTS tiene sus propias condiciones de uso; revisa las de la edición que utilices. El dataset completo no se incluye. Los 8 casos de `data/sample/` son derivados de BraTS 2020 y mantienen las condiciones del original.
- **Referencias:** BraTS (Menze et al., IEEE TMI 2015; Bakas et al., Scientific Data 2017; Bakas et al., arXiv:1811.02629). SegResNet (Myronenko, 2018), implementación de MONAI.
- **Licencia:** código bajo [MIT](LICENSE). **Cita:** [`CITATION.cff`](CITATION.cff) (botón *Cite this repository* de GitHub).
