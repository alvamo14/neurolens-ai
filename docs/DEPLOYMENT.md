# Despliegue

El dashboard no necesita torch ni el modelo (el visor es un componente HTML/JS que Streamlit incrusta; los volúmenes viajan comprimidos, 4-6 MB por caso): lee las predicciones precalculadas de `data/sample/*.npz` (8 casos, float16 comprimido). Solo requiere [requirements-app.txt](../requirements-app.txt).

Antes de desplegar, confirma que `data/sample/` contiene los `.npz` reales (ver [TRAINING.md](TRAINING.md)).

## Hugging Face Spaces (16 GB RAM, CPU)
Opción recomendada: Docker Space, porque funciona igual con cualquier versión de Streamlit.

1. Crea un Space → SDK **Docker** → CPU basic.
2. Sube el repo (incluye `src/`, `app/`, `data/sample/`, `requirements-app.txt` y el `Dockerfile`).
3. Añade este bloque al principio del `README.md` **del Space** (no del repo de GitHub):

```yaml
---
title: NeuroLens-AI
emoji: 🧠
sdk: docker
app_port: 8501
---
```

El `Dockerfile` del repo arranca `streamlit run app/streamlit_app.py` en el puerto 8501.

## Streamlit Community Cloud
Demo publicada: <https://neurolens2026.streamlit.app/>. Se actualiza sola con cada push a `main`.

1. *New app* → repo `alvamo14/neurolens-ai`, rama `main`, archivo `app/streamlit_app.py`.
2. Python 3.11. Streamlit Cloud instala `app/requirements.txt`, que apunta a `requirements-app.txt` (sin torch ni MONAI).
3. El tema oscuro sale de `.streamlit/config.toml` (inclúyelo). Los `.npz` deben estar en el repo (ocupan unos MB cada uno; si superan 100 MB por fichero usa Git LFS).

## Local
```bash
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```
