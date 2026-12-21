# Resultados

## Condiciones
- Datos: BraTS 2020 (369 pacientes con etiqueta). Split por paciente, semilla 42: 258 train / 55 val / 56 test (`reports/splits.json`).
- Entrenamiento en Kaggle (T4), 60 épocas, 6,5 h. Parches 128³, `DiceCELoss`, AdamW, cosine, AMP, EMA 0.999. Una sola semilla.
- Checkpoint elegido por `val_dice_mean` (mejor en la época 45, 0.834).
- Inferencia: ventana deslizante gaussiana, ROI 128³, solape 0.5, umbral 0.5.

## Cómo se eligieron las opciones de inferencia (solo validación)
Se probaron, en los 55 pacientes de validación, 3 opciones: promedio con flips (TTA), jerarquía ET ⊂ TC ⊂ WT y tamaño mínimo de ET. Regla fijada antes: mayor `dice_all` medio sobre WT/TC/ET, y quedarse con la línea base si la ganancia es menor de 0.002.

- Ronda 1 (ET mínimo 0, 200, 500, 1000): mejor con TTA y ET ≥ 1000, justo el extremo de la rejilla (`reports/val_sweep_round1.json`).
- Ronda 2 (0 a 5000): el óptimo pasó a ser 1500, en el interior de la rejilla (`reports/val_sweep.json`). Fueron dos rondas porque el óptimo de la primera estaba en el borde.
- Validación, `dice_all` medio: línea base 0.8275, final 0.8378. La jerarquía no aportó nada.

## Test (56 pacientes)

Configuración final (TTA + ET ≥ 1500):

| Región | n | Dice media [IC95 %] | Dice mediana | HD95 mediana (media) mm | Error vol. mediana cm³ | r volumen |
|---|---|---|---|---|---|---|
| WT | 56 | 0.876 [0.846, 0.900] | 0.909 | 4.3 (14.9) | 6.0 | 0.96 |
| TC | 56 | 0.800 [0.736, 0.854] | 0.889 | 4.2 (8.6) | 2.8 | 0.89 |
| ET | 54 | 0.717 [0.638, 0.786] | 0.816 | 2.2 (4.8) | 2.1 | 0.90 |

Línea base (una pasada, sin posproceso; `reports/metrics_baseline.json`):

| Región | n | Dice media [IC95 %] | Dice mediana | HD95 mediana (media) mm | Error vol. mediana cm³ | r volumen |
|---|---|---|---|---|---|---|
| WT | 56 | 0.873 [0.843, 0.897] | 0.906 | 4.7 (15.8) | 6.3 | 0.96 |
| TC | 56 | 0.800 [0.739, 0.853] | 0.882 | 4.2 (9.6) | 3.0 | 0.89 |
| ET | 54 | 0.750 [0.693, 0.801] | 0.813 | 2.2 (6.8) | 2.3 | 0.90 |

Diferencia pareada por paciente (final menos línea base), IC95 % bootstrap:

| Región | Δ Dice medio | IC95 % | pacientes mejor / peor |
|---|---|---|---|
| WT | +0.003 | [+0.001, +0.006] | 45 / 11 |
| TC | +0.000 | [−0.005, +0.005] | 42 / 14 |
| ET (todos los pacientes) | +0.004 | [−0.051, +0.069] | 44 / 12 |

**Lectura.** El TTA da una mejora pequeña y consistente en WT y en HD95 (la media de HD95 baja en las tres regiones). El filtro de ET pequeños tuvo en validación un efecto mayor (+0.027 en ET) que en test, donde es inconcluyente: elimina los 2 falsos positivos sobre pacientes sin ET, pero también borra algún ET real pequeño, y el Dice de ET sobre pacientes con ET baja de 0.750 a 0.717. Es lo esperable cuando un umbral se ajusta con 55 pacientes. No se cambió la configuración tras ver el test.

## Casos borde
- **ET ausente:** 2 pacientes de test no tienen ET en el ground truth. La línea base predijo ET en ambos; la configuración final en ninguno. `dice_all` de ET: 0.727 (final) frente a 0.723 (base).
- **HD95:** distribución con cola larga; se informan media y mediana.

## Incertidumbre (visor)
Mapa = desviación típica de la probabilidad entre la predicción normal y tres predicciones con flips (un eje cada una), reescalada a 0-255 (0.25 de desviación = máximo). Es una heurística de conjunto, no una probabilidad calibrada.

Comprobación sobre los 8 casos demo con la primera versión de los casos (voxels a menos de 3 de la unión de máscara real y predicción; error = falso positivo u omitido): la incertidumbre separa errores de aciertos con AUC voxel a voxel de **0.82 (WT), 0.80 (TC) y 0.83 (ET)** de media por caso. Varía mucho entre casos (de 0.54 a 0.94), y son 8 casos elegidos por tamaño de tumor, no una evaluación sobre todo el test. Los mapas no han cambiado al fijar la configuración final; las predicciones mostradas sí usan TTA y el filtro de ET.

## Limitaciones
- Una sola partición y una sola semilla: el IC95 % mide la variabilidad entre pacientes, no entre ejecuciones.
- Un único conjunto de datos, sin validación externa.
- El umbral de tamaño de ET se ajustó con 55 pacientes y su efecto en test es inconcluyente.
- Los valores de validación y test difieren por tamaño de muestra, sin señal de fuga.
- Los casos demo se eligieron por tamaño de tumor sobre el test (estratificado, sin mirar el rendimiento) y no son representativos de la distribución de errores.
