# Metodología

## Datos
BraTS 2020/2021: MRI cerebral multimodal (T1, T1ce, T2, FLAIR), co-registrada, remuestreada a 1 mm isotrópico y sin cráneo. Etiquetas: 1 (núcleo necrótico/no realzante), 2 (edema), 4 (tumor realzante). Los datos no se redistribuyen.

Canales de salida (superpuestos, no excluyentes): WT = {1,2,4}, TC = {1,4}, ET = {4}.

## Protocolo sin data leakage
1. Cada carpeta BraTS es un paciente único; el split se hace **por paciente**, nunca por corte ni por parche.
2. IDs ordenados, barajados con `random.Random(seed)` y cortados 70/15/15. Resultado independiente del orden del sistema de ficheros y guardado en `reports/splits.json`.
3. El entrenamiento solo carga `train` y `val`. `val` sirve para elegir el mejor checkpoint (`val_dice_mean`); `test` no se carga durante el entrenamiento.
4. `evaluate.py` se niega a sobrescribir `reports/metrics.json` sin `--force`. El test se evaluó dos veces: con la línea base y, tras elegir opciones de inferencia solo en validación, con la configuración final. Ambas se publican.
5. `tests/test_leakage.py` verifica intersecciones vacías, cobertura total y determinismo.
6. La normalización (z-score por canal sobre voxels no nulos) se calcula por caso, sin estadísticas globales: no hay fuga desde el test.

Nota: BraTS puede contener varios cortes temporales o duplicados de un mismo paciente en algunas ediciones; aquí se asume un ID de carpeta = un paciente, como en BraTS 2020.

## Modelo
`SegResNet` 3D (MONAI), `init_filters=16`, `blocks_down=(1,2,2,4)`, `blocks_up=(1,1,1)`, dropout 0.2, 4 canales de entrada y 3 de salida (logits, sigmoide por región).

## Entrenamiento
- Parches 128³ con `RandCropByPosNegLabeld` (pos:neg = 1:1) guiados por la máscara WT; 2 parches por volumen.
- Aumentación en GPU: flips por eje, escala/desplazamiento de intensidad por canal, ruido gaussiano.
- `DiceCELoss(sigmoid=True)`, AdamW, Cosine Annealing, AMP, EMA de pesos.
- Validación con ventana deslizante sobre volumen completo; se guarda el mejor `val_dice_mean` en fp16.

## Inferencia
Ventana deslizante gaussiana (ROI 128³, solape 0.5), sigmoide, umbral 0.5. Opciones elegidas en validación (`python -m neurolens.sweep`, regla fijada de antemano): promedio de 4 pasadas con flips (TTA) y descarte del ET si se predicen menos de 1500 vóxeles. La jerarquía ET ⊂ TC ⊂ WT está implementada pero no aportó. Ver [RESULTS.md](RESULTS.md).

## Métricas
Por paciente y región:
- **Dice** (media, mediana, IC95 % bootstrap percentil por paciente, 10 000 remuestreos).
- **HD95** en mm sobre las superficies, con el espaciado real del volumen.
- **Volumen** estimado vs. real en cm³ (error absoluto y correlación).

Casos borde (reportados siempre):
| Situación | Dice | HD95 |
|---|---|---|
| GT y predicción vacíos | 1.0 | 0.0 |
| Solo uno vacío | 0.0 | NaN (excluido) |

Las cifras principales (`dice_present`, `hd95_present_mm`) usan solo pacientes con región presente en el GT. `dice_all` aplica la convención a todos. Se informan `n_gt_empty` y `n_false_positive_on_empty_gt` por región, de modo que un ET ausente nunca infla ni se esconde en la media.

## Limitaciones
- Un único conjunto de entrenamiento y una sola partición: sin validación cruzada. La validación externa se limita a BraTS-Africa ([EXTERNAL_VALIDATION.md](EXTERNAL_VALIDATION.md)). El IC95 % refleja variabilidad entre pacientes del test; la de semillas se informa aparte ([RESULTS.md](RESULTS.md#variabilidad-entre-semillas)).
- Modelo ligero optimizado para una T4; no pretende igualar a nnU-Net/ensembles de la competición.
- Casos demo recortados alrededor del tumor solo para visualización; las métricas guardadas son del volumen completo.
- Fuera de BraTS-Africa no se ha evaluado la robustez a otros escáneres, protocolos o patologías.
- No es un dispositivo médico.
