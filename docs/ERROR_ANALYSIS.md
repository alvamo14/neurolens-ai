# Análisis de errores

Calculado a partir de `reports/metrics.json` (configuración final) y `reports/metrics_baseline.json`, sobre los 56 pacientes de test. No se ha reentrenado ni ajustado nada con estos datos: es descriptivo.

## 1. El tamaño del tumor manda

Dice medio por volumen de la región en el ground truth:

| Región | < 5 cm³ | 5–20 cm³ | > 20 cm³ |
|---|---|---|---|
| TC | 0.50 (n=3) | 0.73 (n=16) | 0.85 (n=37) |
| ET | 0.37 (n=11) | 0.78 (n=23) | 0.83 (n=20) |

La correlación de Spearman entre Dice y volumen real es 0.54 (WT), 0.32 (TC) y 0.63 (ET). Las regiones pequeñas puntúan peor por una razón estructural: un error de pocos vóxeles pesa mucho en el Dice cuando la región tiene pocos.

## 2. Peores casos

| Región | Paciente (id) | Dice | Vol. real → predicho (cm³) | Qué pasa |
|---|---|---|---|---|
| WT | 275 | 0.35 | 34.7 → 78.3 | Sobresegmentación (también es uno de los dos pacientes sin ET) |
| WT | 280 | 0.68 | 39.2 → 73.8 | Sobresegmentación |
| WT | 048 | 0.68 | 29.2 → 16.2 | Infrasegmentación |
| TC | 280 | 0.06 | 0.8 → 26.0 | Núcleo casi inexistente en el GT; el modelo predice uno grande |
| TC | 236 | 0.11 | 57.5 → 3.8 | Núcleo grande no detectado |
| TC | 259 | 0.29 | 13.6 → 78.3 | Sobresegmentación |

Hay errores en las dos direcciones, así que no es un sesgo sistemático del modelo hacia predecir de más o de menos. TC tiene 5 pacientes por debajo de 0.5, y WT solo 1.

## 3. Efecto del filtro de ET

El filtro (descartar ET si se predicen menos de 1500 vóxeles) se eligió en validación. En test hace dos cosas:

- **Elimina los 2 falsos positivos** en pacientes sin ET (275 y 310): sin filtro, Dice 0 en ambos; con filtro, predicción vacía.
- **Anula 5 casos con ET pequeño pero real**, cuyo Dice pasa a 0:

| Paciente | Dice ET sin filtro | Dice ET con filtro | Vol. ET real (cm³) |
|---|---|---|---|
| 048 | 0.66 | 0.00 | 2.0 |
| 141 | 0.44 | 0.00 | 0.7 |
| 303 | 0.44 | 0.00 | 1.3 |
| 328 | 0.19 | 0.00 | 1.0 |
| 333 | 0.27 | 0.00 | 8.8 |

Es la razón de que el Dice de ET sobre pacientes con ET baje de 0.750 a 0.717 mientras el resultado conjunto (contando los pacientes sin ET) apenas cambia (0.723 → 0.727). Es un compromiso clínico real: el filtro favorece no inventar realce donde no lo hay, a costa de perder realces muy pequeños. Un umbral más bajo o uno por probabilidad en lugar de por tamaño podría equilibrarlo mejor, pero habría que elegirlo en validación y reevaluar el test, que ya se ha usado dos veces.

## 4. Limitaciones de este análisis

- 56 pacientes y una semilla: los grupos por tamaño tienen pocos casos (por ejemplo, TC < 5 cm³ son 3).
- Los cinco casos del filtro se identificaron mirando el test, así que sirven para entender el comportamiento, no para ajustar el umbral.
