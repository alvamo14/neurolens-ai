"""NeuroLens-AI dashboard: multi-view MRI viewer with ground-truth and prediction overlays.

CPU-only and torch-free: it reads precomputed predictions from ``data/sample/*.npz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurolens.samples import load_sample  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample"
REGIONS = ("WT", "TC", "ET")
COLORS = {"WT": (255, 214, 0), "TC": (255, 59, 48), "ET": (10, 190, 255)}
MODALITIES = ("FLAIR", "T1ce", "T1", "T2")


@st.cache_data(show_spinner=False)
def _load(path: str) -> dict:
    return load_sample(path)


def _orient(slice2d: np.ndarray) -> np.ndarray:
    """Display orientation: superior/anterior up."""
    return np.flipud(slice2d.T)


def _edge(mask: np.ndarray) -> np.ndarray:
    """1-pixel inner outline of a 2D boolean mask (4-neighbour erosion)."""
    p = np.pad(mask, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def _grey(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    g = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=-1)


def _blend(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    rgb[mask] = ((1 - alpha) * rgb[mask] + alpha * np.array(color)).astype(np.uint8)


def render(
    vol: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    axis: int,
    idx: int,
    pos: tuple[int, int],
    window: tuple[float, float],
    show_gt: bool,
    show_pred: bool,
    regions: list[str],
    alpha: float,
    crosshair: bool,
) -> np.ndarray:
    """Compose one RGB view: grayscale slice, GT filled, prediction as outline, crosshair."""

    def take(a: np.ndarray) -> np.ndarray:
        return _orient(np.take(a, idx, axis=axis))

    rgb = _grey(take(vol), *window)
    for name in REGIONS:  # WT first so ET ends up on top
        if name not in regions:
            continue
        i = REGIONS.index(name)
        if show_gt:
            _blend(rgb, take(gt[i]), COLORS[name], alpha)
        if show_pred:
            rgb[_edge(take(pred[i]))] = COLORS[name]
    if crosshair:
        h, w = rgb.shape[:2]
        row, col = pos
        rgb[max(0, min(h - 1, row)), ::4] = (255, 255, 255)
        rgb[::4, max(0, min(w - 1, col))] = (255, 255, 255)
    return rgb


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="NeuroLens-AI", page_icon="🧠", layout="wide")
    st.title("🧠 NeuroLens-AI · 3D brain tumor segmentation")
    st.warning(
        "**Aviso médico:** proyecto educativo y de investigación. No es un dispositivo médico "
        "y no debe usarse para diagnóstico ni decisiones clínicas."
    )

    files = sorted(SAMPLE_DIR.glob("*.npz"))
    if not files:
        st.info(
            "No hay casos en `data/sample/`. Genera casos reales con "
            "`python -m neurolens.samples` tras entrenar, o uno sintético de prueba con "
            "`python -m neurolens.samples --synthetic`."
        )
        return

    with st.sidebar:
        st.header("Caso")
        path = st.selectbox("Caso de muestra", files, format_func=lambda p: p.stem)
        sample = _load(str(path))
        meta = sample["meta"]
        names = {"flair": "FLAIR", "t1ce": "T1ce", "t1": "T1", "t2": "T2"}
        mods = [names[m] for m in meta["modalities"]]
        mod_name = st.selectbox("Modalidad MRI", mods)
        st.header("Superposición")
        show_gt = st.toggle("Máscara real (relleno)", value=True)
        show_pred = st.toggle("Predicción del modelo (contorno)", value=True)
        regions = st.multiselect("Sub-regiones", list(REGIONS), default=list(REGIONS))
        alpha = st.slider("Transparencia", 0.0, 1.0, 0.45, 0.05)
        crosshair = st.toggle("Cruz de referencia", value=True)
        st.caption("WT amarillo · TC rojo · ET azul")

    if meta.get("synthetic"):
        st.error("Caso SINTÉTICO de demostración de la interfaz: no son datos reales.")

    vol = sample["image"][mods.index(mod_name)]
    gt, pred = sample["gt"], sample["pred"]
    nx, ny, nz = vol.shape
    nonzero = vol[vol > 0]
    window = (
        (float(np.percentile(nonzero, 1)), float(np.percentile(nonzero, 99)))
        if nonzero.size
        else (0.0, 1.0)
    )

    c = st.columns(3)
    x = c[2].slider("Sagital (x)", 0, nx - 1, nx // 2)
    y = c[1].slider("Coronal (y)", 0, ny - 1, ny // 2)
    z = c[0].slider("Axial (z)", 0, nz - 1, nz // 2)
    kw = {"window": window, "show_gt": show_gt, "show_pred": show_pred,
          "regions": regions, "alpha": alpha, "crosshair": crosshair}
    # Axial shows (x, y), coronal (x, z), sagittal (y, z); crosshair = (row, col) after orient.
    c[0].image(render(vol, gt, pred, 2, z, (ny - 1 - y, x), **kw), caption=f"Axial z={z}")
    c[1].image(render(vol, gt, pred, 1, y, (nz - 1 - z, x), **kw), caption=f"Coronal y={y}")
    c[2].image(render(vol, gt, pred, 0, x, (nz - 1 - z, y), **kw), caption=f"Sagital x={x}")

    st.subheader(f"Métricas del caso · {meta['case_id']}")
    st.caption("Calculadas sobre el volumen completo (no sobre el recorte mostrado).")
    metrics = meta.get("metrics", {})
    cols = st.columns(len(REGIONS))
    for col, name in zip(cols, REGIONS, strict=True):
        m = metrics.get(name)
        if m is None:
            continue
        dice = "N/A (sin GT)" if m["gt_empty"] and m["pred_empty"] else f"{m['dice']:.3f}"
        col.metric(f"Dice {name}", dice)
        col.caption(
            f"Volumen real **{m['vol_gt_cm3']:.1f}** cm³ · "
            f"estimado **{m['vol_pred_cm3']:.1f}** cm³"
        )
        if m["gt_empty"]:
            col.caption("Sin región en la verdad terreno.")


main()
