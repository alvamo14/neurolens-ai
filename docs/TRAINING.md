# Entrenamiento en Kaggle (GPU T4)

## 1. Preparar
1. Crea un notebook en Kaggle, **Accelerator → GPU T4**, Internet activado.
2. *Add data*: un dataset BraTS 2020 o 2021 (carpetas por paciente con `_flair`, `_t1ce`, `_t1`, `_t2`, `_seg`, `.nii` o `.nii.gz`).
3. Pega [notebooks/train_kaggle.py](../notebooks/train_kaggle.py) en una celda y ejecútala.

Prueba rápida antes de la buena: en `CFG` pon `max_patients = 12` y `epochs = 2`.

## 2. Qué hace
- Descubre pacientes, crea el split 70/15/15 (seed 42), verifica 0 intersección y escribe `reports/splits.json`.
- Entrena con parches 128³, AMP, EMA y aumentación en GPU. Valida cada `val_interval` épocas.
- Guarda el mejor checkpoint en fp16 y un punto de reanudación `models/last.pt`.
- Si la sesión se corta, vuelve a ejecutar la celda: reanuda desde `last.pt`. Para al llegar a `time_budget_hours`.

Salidas en `/kaggle/working`: `models/segresnet_best_fp16.pt`, `reports/splits.json`, `reports/training_log.json`, `reports/training_curves.png`.

## 3. Evaluar una sola vez y crear casos demo
En una celda nueva del mismo notebook:

```bash
!git clone https://github.com/alvamo14/neurolens-ai.git
%cd neurolens-ai
!pip install -q -e .
!mkdir -p models reports && cp /kaggle/working/models/segresnet_best_fp16.pt models/ && cp /kaggle/working/reports/splits.json reports/
!sed -i 's#data/BraTS2020#/kaggle/input/<tu-dataset>#' configs/config.yaml
!python -m neurolens.evaluate
!python -m neurolens.samples
```

Descarga `reports/metrics.json`, `models/segresnet_best_fp16.pt` y `data/sample/*.npz` y súbelos al repo. Actualiza la tabla de resultados del README con `metrics.json`.

## 4. Reproducir en local
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # o CUDA
pip install -e ".[dev]"
# edita configs/config.yaml -> paths.data_root
python -m neurolens.evaluate
```

## Notas
- Los hiperparámetros del script de Kaggle (`CFG`) reflejan `configs/config.yaml`; si cambias uno, cámbialo en ambos.
- No ajustes hiperparámetros mirando el resultado de `evaluate.py`: usa solo `val`.
