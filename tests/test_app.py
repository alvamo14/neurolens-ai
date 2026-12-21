"""Smoke test of the Streamlit dashboard with a synthetic case."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from neurolens.samples import make_synthetic_case, save_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_app_renders_synthetic_case() -> None:
    target = ROOT / "data" / "sample" / "synthetic_demo.npz"
    existed = target.exists()
    if not existed:
        case = make_synthetic_case(shape=(48, 56, 44))
        save_sample(target, case, case["meta"])
    try:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
        assert not at.exception
        assert any("Aviso médico" in m.value for m in at.markdown)
        assert len(at.selectbox) == 1
    finally:
        if not existed:
            target.unlink()
