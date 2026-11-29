"""Navigation regression: the binary-model menu entry and model selector open the Rasch/1PL-4PL pages."""
from pathlib import Path
import pytest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
MODELS = ("Rasch", "1PL", "2PL", "3PL", "4PL")


@pytest.mark.parametrize("model", MODELS)
def test_binary_direct_navigation(model):
    st = pytest.importorskip("streamlit.testing.v1")
    at = st.AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    assert not any(x.key == "binary_irt_quick_model" for x in at.selectbox)
    assert not any(x.key == "binary_irt_quick_go" for x in at.button)
    at.button(key="nav_MTK: Python mirt Rasch").click().run()          # menu entry: İki Kategorili Modeller
    if model != "Rasch":                                                # shared model selector
        next(w for w in at.segmented_control if w.key.startswith("nav_family_")).set_value(model).run()
    assert not at.exception
    assert at.session_state["nav_page"] == f"MTK: Python mirt {model}"
