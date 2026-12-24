# Resultados

## Condiciones
- Datos: BraTS 2020 (369 pacientes con etiqueta). Split por paciente, semilla 42: 258 train / 55 val / 56 test (`reports/splits.json`).
- Entrenamiento en Kaggle (T4), 60 épocas, 6,5 h. Parches 128³, `DiceCELoss`, AdamW, cosine, AMP, EMA 0.999. Estas tablas son de la semilla 42; las otras dos, en [Variabilidad entre semillas](#variabilidad-entre-semillas).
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

## Incertidumbre (vista «Dudas» del visor)
Mapa = desviación típica de la probabilidad entre la predicción normal y tres predicciones con flips (un eje cada una), reescalada a 0-255 (0.25 de desviación = máximo). Es una heurística de conjunto, no una probabilidad calibrada.

Comprobación sobre los 8 casos demo con la primera versión de los casos (voxels a menos de 3 de la unión de máscara real y predicción; error = falso positivo u omitido): la incertidumbre separa errores de aciertos con AUC voxel a voxel de **0.82 (WT), 0.80 (TC) y 0.83 (ET)** de media por caso. Varía mucho entre casos (de 0.54 a 0.94), y son 8 casos elegidos por tamaño de tumor, no una evaluación sobre todo el test. Los mapas no han cambiado al fijar la configuración final; las predicciones mostradas sí usan TTA y el filtro de ET.

## Limitaciones
- Una sola partición de pacientes, sin validación cruzada. El IC95 % mide la variabilidad entre pacientes; la variabilidad entre ejecuciones se resume abajo con 3 semillas.
- Un único conjunto de entrenamiento; la única validación externa es BraTS-Africa ([EXTERNAL_VALIDATION.md](EXTERNAL_VALIDATION.md)).
- El umbral de tamaño de ET se ajustó con 55 pacientes y su efecto en test es inconcluyente.
- Los valores de validación y test difieren por tamaño de muestra, sin señal de fuga.
- Los casos demo se eligieron por tamaño de tumor sobre el test (estratificado, sin mirar el rendimiento) y no son representativos de la distribución de errores.

## Variabilidad entre semillas

Se entrenaron dos semillas adicionales (1 y 2) con el mismo script, la misma partición de pacientes (`split_seed` fijo; el kernel de evaluación comprueba que los tres conjuntos coinciden con los publicados) y la misma configuración de inferencia fijada antes (promedio de 4 pasadas con flips, ET mínimo de 1500 vóxeles). Cada una se evaluó en test una sola vez. Datos en `reports/metrics_seed1.json`, `reports/metrics_seed2.json` y `reports/seeds_summary.json`.

Mejor época y Dice de validación (media): semilla 42, época 45, 0.834; semilla 1, época 42, 0.815; semilla 2, época 57, 0.832.

| Métrica | Semilla 42 | Semilla 1 | Semilla 2 | Media ± desviación |
|---|---|---|---|---|
| Dice WT | 0.876 | 0.867 | 0.870 | 0.871 ± 0.004 |
| Dice TC | 0.800 | 0.808 | 0.816 | 0.808 ± 0.008 |
| Dice ET (pacientes con ET) | 0.717 | 0.738 | 0.753 | 0.736 ± 0.018 |
| Dice ET (todos los pacientes) | 0.727 | 0.730 | 0.761 | 0.739 ± 0.019 |
| HD95 mediana WT (mm) | 4.3 | 4.8 | 3.6 | 4.2 ± 0.6 |
| HD95 mediana TC (mm) | 4.2 | 3.8 | 3.9 | 4.0 ± 0.2 |
| HD95 mediana ET (mm) | 2.2 | 2.0 | 2.0 | 2.1 ± 0.1 |
| Correlación de volumen WT | 0.961 | 0.954 | 0.960 | 0.959 ± 0.004 |
| Correlación de volumen TC | 0.890 | 0.850 | 0.887 | 0.876 ± 0.022 |
| Correlación de volumen ET | 0.902 | 0.919 | 0.954 | 0.925 ± 0.027 |

- **Lectura:** WT y TC son muy estables (desviación de 0.004 a 0.008). ET varía más (0.018), como era de esperar en la región más pequeña. La semilla 42, la que se publicó primero, es la más baja en ET, así que no es un resultado favorecido por la semilla.
- **Falsos positivos sobre pacientes sin ET:** 0 en las semillas 42 y 2, y 1 en la semilla 1 (de 2 pacientes sin ET).
- **Límites:** con 3 semillas la desviación estándar es una estimación gruesa. Todas se evalúan sobre los mismos 56 pacientes, por lo que no recogen la variabilidad por la elección del conjunto de test. No hay validación cruzada.
