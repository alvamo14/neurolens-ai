# Validación externa: BraTS-Africa

## Protocolo (fijado antes de ejecutar)

- **Datos:** los 95 casos de glioma de BraTS-Africa (centros de Nigeria). Ninguno está en BraTS 2020. Se excluyen los 51 casos de otras neoplasias, porque el modelo solo se entrenó con gliomas. No se descarta ningún caso según el resultado.
- **Modelos:** los pesos ya publicados de las semillas 42, 1 y 2. Sin reentrenar, sin ajuste fino y sin recalibrar umbrales.
- **Inferencia principal:** la configuración final (4 pasadas con flips, ET mínimo de 1500 vóxeles).
- **Análisis secundario:** las mismas predicciones sin el filtro de ET, para ver si el filtro ayuda fuera de los datos en los que se eligió. No sirve para elegir configuración.
- **Etiquetas:** BraTS-Africa usa 3 para el realce; se convierte a 4 antes de formar WT, TC y ET.
- **Métricas:** las mismas que en el test interno (Dice, HD95, volúmenes, IC95 % bootstrap por paciente).
- **Alcance:** es otro centro y otra población, pero el preprocesado es el de BraTS (co-registro, 1 mm, cráneo eliminado). No mide el rendimiento sobre imágenes clínicas sin procesar.

## Resultados

95 pacientes, media ± desviación entre las 3 semillas. La columna interna es el test de BraTS 2020 (56 pacientes), también como media de las 3 semillas. Datos en `reports/external_seed*.json`.

| Métrica | BraTS 2020 (interno) | BraTS-Africa (externo) |
|---|---|---|
| Dice WT, media | 0.871 | 0.864 ± 0.003 |
| Dice TC, media | 0.808 | 0.731 ± 0.023 |
| Dice ET, media | 0.736 | 0.738 ± 0.022 |
| Dice WT, mediana | 0.906 | 0.924 ± 0.003 |
| Dice TC, mediana | 0.896 | 0.864 ± 0.012 |
| Dice ET, mediana | 0.818 | 0.823 ± 0.016 |
| HD95 mediana WT (mm) | 4.2 | 4.9 |
| HD95 mediana TC (mm) | 4.0 | 7.6 |
| HD95 mediana ET (mm) | 2.1 | 3.6 |

IC95 % por paciente (semilla 42): WT [0.820, 0.896], TC [0.643, 0.764], ET [0.664, 0.763].

### Lectura

- **WT y ET se mantienen** en Dice medio; **TC cae** unos 0.08 y es donde peor transfiere el modelo.
- **La mediana se sostiene, la cola no:** con la semilla 42, el Dice queda por debajo de 0.5 en 5 pacientes para WT, 22 para TC y 12 para ET, de 95.
- **Bordes peores:** la HD95 mediana crece en las tres regiones.
- **Volumen menos fiable:** correlación de Pearson (semilla 42) de 0.70 en WT y 0.49 en TC, frente a 0.96 y 0.89 en el test interno; ET se mantiene en 0.87. El ET se infraestima (mediana -6.7 cm³).
- **Filtro de ET:** ningún paciente de este conjunto carece de ET, así que aquí el filtro no puede evitar falsos positivos, solo costar. Sin filtro, el Dice de ET es 0.742 frente a 0.738: una diferencia mínima. No se cambia la configuración por este resultado.

### Límites

- El preprocesado es el de BraTS; no se ha probado con imágenes clínicas sin procesar.
- Las cifras de los dos conjuntos no son pacientes emparejados: la diferencia mezcla escáner, población y composición de los tumores, y este análisis no separa esas causas.

