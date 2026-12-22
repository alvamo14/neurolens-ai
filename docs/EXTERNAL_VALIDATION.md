# Validación externa: BraTS-Africa

## Protocolo (fijado antes de ejecutar)

- **Datos:** los 95 casos de glioma de BraTS-Africa (centros de Nigeria). Ninguno está en BraTS 2020. Se excluyen los 51 casos de otras neoplasias, porque el modelo solo se entrenó con gliomas. No se descarta ningún caso según el resultado.
- **Modelos:** los pesos ya publicados de las semillas 42, 1 y 2. Sin reentrenar, sin ajuste fino y sin recalibrar umbrales.
- **Inferencia principal:** la configuración final (4 pasadas con flips, ET mínimo de 1500 vóxeles).
- **Análisis secundario:** las mismas predicciones sin el filtro de ET, para ver si el filtro ayuda fuera de los datos en los que se eligió. No sirve para elegir configuración.
- **Etiquetas:** BraTS-Africa usa 3 para el realce; se convierte a 4 antes de formar WT, TC y ET.
- **Métricas:** las mismas que en el test interno (Dice, HD95, volúmenes, IC95 % bootstrap por paciente).
- **Alcance:** es otro centro y otra población, pero el preprocesado es el de BraTS (co-registro, 1 mm, cráneo eliminado). No mide el rendimiento sobre imágenes clínicas sin procesar.
