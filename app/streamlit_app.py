"""NeuroLens-AI dashboard.

Streamlit only picks the case; the viewer itself (``viewer.html``) runs in the browser so that
slicing, overlays and animations are instant. CPU-only and torch-free: it reads precomputed
predictions from ``data/sample/*.npz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurolens.samples import load_sample  # noqa: E402
from neurolens.viewer import build_payload, render_html  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample"
TEMPLATE = Path(__file__).with_name("viewer.html")
VIEWER_HEIGHT = 1440  # initial value: the viewer then fits the frame to its content

CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"] {visibility:hidden; height:0}
.block-container {padding-top:1.4rem; padding-bottom:1rem; max-width:1500px}
.nl-title {display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin-bottom:.2rem}
div.nl-title .nl-logo {font-size:2.3rem; line-height:1.15; margin:0; padding:0;
  font-weight:700; letter-spacing:-.02em;
  background:linear-gradient(120deg,#9db4ff,#4be3c4); -webkit-background-clip:text;
  background-clip:text; color:transparent}
.nl-title span {color:#8b97ad; font-size:.95rem}
.nl-note {color:#6f7b91; font-size:.8rem; text-align:center; margin:.2rem 0 1rem}
iframe {border:0; border-radius:16px}
/* the viewer sets its own height: its wrappers must follow it */
div[data-testid="stElementContainer"]:has(iframe),
div[data-testid="stElementContainer"] div:has(> iframe) {
  height:auto !important; min-height:0 !important; flex:0 0 auto !important}
</style>
"""


@st.cache_data(show_spinner=False)
def _payload(path: str) -> dict:
    return build_payload(load_sample(path))


def _case_label(path: Path) -> str:
    """Short name for the selector: ``BraTS20_Training_017`` -> ``Caso 017``."""
    return path.stem.replace("BraTS20_Training_", "Caso ")


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="NeuroLens-AI", page_icon="🧠", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="nl-title"><div class="nl-logo">NeuroLens</div>'
        "<span>Tumores cerebrales en 3D a partir de una resonancia · Demo de investigación</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    files = sorted(SAMPLE_DIR.glob("*.npz"))
    if not files:
        st.info(
            "No hay casos en `data/sample/`. Genera casos reales con "
            "`python -m neurolens.samples` tras entrenar, o uno sintético de prueba con "
            "`python -m neurolens.samples --synthetic`."
        )
        return

    path = st.selectbox("Paciente", files, format_func=_case_label)
    payload = _payload(str(path))
    if payload["synthetic"]:
        st.error("Caso SINTÉTICO de demostración de la interfaz: no son datos reales.")
    html = render_html(payload, TEMPLATE)  # our own HTML and data, never user input
    if hasattr(st, "iframe"):
        st.iframe(html, height=VIEWER_HEIGHT)
    else:  # older Streamlit
        components.html(html, height=VIEWER_HEIGHT, scrolling=True)
    st.markdown(
        '<p class="nl-note">Aviso médico: proyecto educativo, no apto para diagnóstico ni '
        "decisiones clínicas.</p>",
        unsafe_allow_html=True,
    )


main()
