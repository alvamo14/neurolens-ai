# ARCHITECTURE — NeuroLens-AI

Segmentación 3D de tumores cerebrales (BraTS) con SegResNet + visor interactivo en el navegador.
**Herramienta de investigación/educativa, no producto sanitario.**

## Flujo híbrido
- **Entrenar**: Kaggle GPU con `notebooks/train_kaggle.py` (autocontenido, pegar en UNA celda).
- **Evaluar y generar casos**: donde estén los datos de BraTS, con los módulos de `src/neurolens/`.
- **Tests y app**: CPU. La app no importa torch ni MONAI: lee predicciones precalculadas.
- Artefactos → repo: `models/segresnet_best_fp16.pt`, `reports/*.json`, `data/sample/*.npz`.

## Módulos (`src/neurolens/`)
| Módulo | Responsabilidad |
|---|---|
| `config.py` | Carga `configs/config.yaml`. |
| `dataset.py` | Descubre pacientes, **split por paciente** y lectura/escritura de `splits.json`. |
| `transforms.py` | Orientación RAS, z-score por canal, etiquetas → WT/TC/ET, parches y aumentación en GPU. |
| `model.py` | Construye SegResNet; guarda y carga pesos en fp16. |
| `inference.py` | Ventana deslizante, TTA con flips, incertidumbre y posproceso. |
| `metrics.py` | Dice, HD95, volúmenes y bootstrap por paciente (solo numpy/scipy). |
| `sweep.py` | Elige las opciones de inferencia **solo en validación**. |
| `evaluate.py` | Evaluación en test → `reports/metrics.json`. No sobrescribe sin `--force`. |
| `external.py` | Validación externa en BraTS-Africa. |
| `samples.py` | Casos de muestra `.npz`, estratificados por tamaño de tumor; caso sintético para la interfaz. |
| `viewer.py` | Empaqueta un caso (uint8 + zlib + base64) e inyecta los datos en `app/viewer.html`. |

## App
- `app/streamlit_app.py` elige el caso e incrusta el visor. Todo lo demás ocurre en el navegador.
- `app/viewer.html` contiene los cortes 2D (canvas) y el 3D (WebGL2), sin dependencias externas.
- **3D:** *ray casting* del volumen en un *fragment shader*. Corteza y tumor son isosuperficies sobre máscaras
  suavizadas; el corte se calcula de forma analítica y muestra la resonancia en sus paredes.
- La resolución interna se adapta a la velocidad de la GPU y sube cuando la imagen está quieta.
- Los ejes son RAS en las tres vistas y en el 3D (+x derecha, +y anterior, +z superior).

## Convenciones (no romper)
1. **Nada hardcodeado**: rutas, hiperparámetros y opciones de inferencia → `configs/config.yaml`.
2. **Cero data leakage**: split siempre por paciente. Las opciones se eligen en validación y el test solo se reporta.
3. `train_kaggle.py` **duplica a propósito** el modelo y el split: si cambias uno, cambia el otro.
4. La app no debe importar torch ni MONAI. `samples.py`, `metrics.py` y `viewer.py` se importan sin ellos.
5. El formato binario del visor lo definen `viewer.build_payload` y el arranque de `viewer.html`: cámbialos juntos.
   `tests/test_viewer.py` fija el formato en el lado de Python.
6. Las máscaras suavizadas son solo para dibujar. Ningún número mostrado sale de ellas.
7. Las métricas de los casos se calculan sobre el volumen completo, antes de recortar.
