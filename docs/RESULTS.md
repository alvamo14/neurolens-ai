# Resultados

## Condiciones
- Datos: BraTS 2020 (369 pacientes con etiqueta). Split por paciente, semilla 42: 258 train / 55 val / 56 test (`reports/splits.json`).
- Entrenamiento en Kaggle (T4), 60 épocas, 6,5 h. Parches 128³, `DiceCELoss`, AdamW, cosine, AMP, EMA 0.999. Una sola semilla.
- Selección del checkpoint por `val_dice_mean` en validación: mejor en la época 45 (0.834). El test no se usó para decidir nada.
- Inferencia: ventana deslizante gaussiana, ROI 128³, solape 0.5, umbral 0.5, sin TTA ni jerarquía.
- Evaluación sobre el test, una sola vez: `reports/metrics.json`.

## Test (56 pacientes)

| Región | n | Dice media [IC95 %] | Dice mediana | HD95 mediana (media) mm | Error vol. mediana cm³ | r volumen |
|---|---|---|---|---|---|---|
| WT | 56 | 0.873 [0.843, 0.897] | 0.906 | 4.7 (15.8) | 6.3 | 0.96 |
| TC | 56 | 0.800 [0.739, 0.853] | 0.882 | 4.2 (9.6) | 3.0 | 0.89 |
| ET | 54 | 0.750 [0.693, 0.801] | 0.813 | 2.2 (6.8) | 2.3 | 0.90 |

## Casos borde
- **ET ausente:** 2 pacientes de test no tienen ET en el ground truth y el modelo predice ET en los dos. Con la convención Dice = 0 para ese caso, `dice_all` de ET es 0.723 frente a 0.750 en los pacientes que sí lo tienen.
- **HD95:** distribución con cola larga. La media (WT 15.8 mm) se debe a pocos pacientes con falsos positivos lejanos del tumor; la mediana es mucho más baja. Se informan ambas.

## Incertidumbre (visor)
Mapa = desviación típica de la probabilidad entre la predicción normal y tres predicciones con flips (un eje cada una), reescalada a 0-255 (0.25 de desviación = máximo). Es una heurística de conjunto, no una probabilidad calibrada.

Comprobación sobre los 8 casos demo (voxels a menos de 3 de la unión de máscara real y predicción; error = falso positivo u omitido): la incertidumbre separa errores de aciertos con AUC voxel a voxel de **0.82 (WT), 0.80 (TC) y 0.83 (ET)** de media por caso. Varía mucho entre casos (de 0.54 a 0.94), y son 8 casos elegidos por tamaño de tumor, no una evaluación sobre todo el test.

## Limitaciones
- Una sola partición y una sola semilla: el IC95 % mide la variabilidad entre pacientes, no entre ejecuciones.
- Un único conjunto de datos, sin validación externa.
- Los valores de validación (0.876 / 0.806 / 0.816 en la última época) y los de test difieren un poco por tamaño de muestra, no hay señal de fuga.
- Los casos demo se eligieron por tamaño de tumor sobre el test (estratificado, sin mirar el rendimiento) y no son representativos de la distribución de errores.
