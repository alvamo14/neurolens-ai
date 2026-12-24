# Guía de contribución

Reglas del proyecto; cualquier cambio debe respetarlas. El detalle de módulos y convenciones está en [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Estándar de código
- Python 3.10+ con *type hints*, modular, sin notebooks en `src/`. Lint con `ruff`.
- Sin `TODO`s ni código muerto.

## Reglas de ingeniería ML
1. **Cero data leakage.** Split siempre por paciente. Las opciones de inferencia se eligen solo en validación.
2. **Guiado por configuración.** Rutas, hiperparámetros y semillas viven en `configs/config.yaml`.
3. **Reglas fijadas de antemano.** No se cambian a posteriori tras ver el test ni la validación externa.
4. **Tests** para todo módulo crítico (split, métricas, modelo, inferencia, visor) con datos sintéticos.
5. `train_kaggle.py` duplica a propósito el modelo y el split: si cambias uno, cambia el otro.

## Flujo de trabajo
```bash
pip install -e ".[dev]"
ruff check src tests app notebooks
pytest
```
Ambos deben pasar en verde antes de proponer un cambio (los ejecuta también el CI). Las métricas publicadas
deben salir de los scripts del repo, nunca editarse a mano.
